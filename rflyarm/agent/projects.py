"""Run a confirmed, immutable ROS 2 project against the console's local simulation."""

from __future__ import annotations

import json
import os
from pathlib import Path
import selectors
import shutil
import stat
import subprocess
import tempfile
import time
import unicodedata

from rflyarm.agent.experiments import MAX_OUTPUT, valid_artifact

TEMPLATES = ("blank", "ros2", "vision", "mapping", "navigation")


def template_files(template):
    if template not in TEMPLATES:
        raise ValueError("请选择有效的 ROS 2 项目模板")
    if template == "blank":
        return {"main.py": ""}
    root = Path(__file__).with_name("templates") / template
    return {
        path.relative_to(root).as_posix(): path.read_text(encoding="utf-8")
        for path in sorted(root.rglob("*"))
        if path.is_file() and "__pycache__" not in path.parts
    }


def project_context(instruction, files):
    """Describe only public APIs available inside the project runner."""
    return """仿真项目可直接 import cv2、numpy、scipy 及下列内置模块。无需安装或复制内置模块。
建议将入口组织在 main.py，算法或航线配置放在 src/xxx.py，通过 from src.xxx import ... 导入。
保存图像用 cv2.imwrite，图上标签用 ASCII。指标值将 numpy 类型转为 Python 原生类型。
相机任务首选 from rfly_sim import camera，调用 frame = camera("hand") 或 camera("head")。
返回真实相机最新非黑 BGR uint8 图 (480,640,3)，接口已完成 ROS 2 订阅。需要识别时请自行编写 OpenCV 检测、标注和指标代码。红色圆球可结合 HSV 两段红色和轮廓圆度排除同色夹爪，不要硬编码检测位置。
雷达移动建图任务优先使用 from rfly_sim import fly_scans 和 from laser_slam import LaserSLAM。
仅在用户明确要求飞行或移动时可调用 fly_scans(waypoints, on_scan)，第一个位置参数是 map 坐标的 (x,y,z) 米制航点列表，至多 12 个，|x|,|y|≤1，0.8≤z≤2.5。接口已处理必要的起飞、位置控制、安全检查、超时和点云订阅。
第二个位置参数是单参数回调，每帧只收到雷达系 xyz 数组 (N,3)，无真值位姿。同步遍历航线完成后返回接收帧数 int，不能迭代它。不要重复初始化 rclpy 或自己启动仿真。
二维激光 SLAM 用 slam = LaserSLAM()，传 slam.update 作为回调，逐帧用点云配准估计位姿并累计地图。结束后 slam.render() 返回已绘制地图及轨迹的 BGR 图；slam.trajectory 为 (x,y,yaw) 列表，可写 CSV；slam.metrics() 返回可序列化字典。不要调用未说明的方法。
原生 ROS 2 接口包括 /hand_camera/color/image_raw 和 /head_camera/color/image_raw (Image rgb8, BEST_EFFORT)，/lidar/points (PointCloud2, RELIABLE)，/drone/pose (PoseStamped)。反馈与运动指令深度均为 1。/task/command 用 RELIABLE 深度 10。
"""


def _launch(root):
    domain = os.environ.get("ROS_DOMAIN_ID", "")
    if os.environ.get("ROS_LOCALHOST_ONLY") != "1" or not domain.isdecimal() or not int(domain):
        raise ValueError("项目需要独立的本机 ROS 2 域")
    if not shutil.which("bwrap"):
        raise ValueError("运行 ROS 2 项目需要在仿真主机安装 bubblewrap")
    # Do not inherit browser credentials, the user's home, shell or project checkout.
    env = {
        "PATH": "/opt/ros/humble/bin:/usr/bin:/bin",
        "LANG": "C.UTF-8",
        "HOME": "/tmp",
        "ROS_DOMAIN_ID": domain,
        "ROS_LOCALHOST_ONLY": "1",
        # Use loopback DDS across the private /dev/shm boundary.
        "RMW_IMPLEMENTATION": "rmw_cyclonedds_cpp",
        "RFLYARM_OUTPUT": "/output",
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "OPENBLAS_NUM_THREADS": "1",
    }
    for key in ("PYTHONPATH", "LD_LIBRARY_PATH", "AMENT_PREFIX_PATH", "ROS_VERSION",
                "ROS_PYTHON_VERSION", "ROS_DISTRO"):
        if key in os.environ:
            env[key] = os.environ[key]
    env["PYTHONPATH"] = os.pathsep.join(filter(None, ("/opt/rfly", env.get("PYTHONPATH"))))
    cmd = [
        "bwrap", "--unshare-all", "--share-net", "--die-with-parent", "--cap-drop", "ALL",
        "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",
    ]
    for path in ("/usr", "/bin", "/lib", "/lib64", "/opt/ros", "/etc/alternatives",
                 "/etc/ld.so.cache", "/etc/hosts", "/etc/resolv.conf", "/etc/nsswitch.conf"):
        if Path(path).exists():
            cmd.extend(["--ro-bind", path, path])
    # Only expose the sensor helpers and their standalone dependencies.
    agent = Path(__file__).resolve().parent
    helpers = {
        "rfly_sim.py": agent / "runtime/rfly_sim.py",
        "laser_slam.py": agent / "runtime/laser_slam.py",
        "_rfly_flight.py": agent / "templates/navigation/main.py",
        "_rfly_points.py": agent / "templates/mapping/main.py",
    }
    for module, path in helpers.items():
        cmd.extend(["--ro-bind", str(path), f"/opt/rfly/{module}"])
    cmd.extend([
        "--ro-bind", str(root / "source"), "/project",
        "--bind", str(root / "output"), "/output", "--chdir", "/project",
        "/usr/bin/prlimit", "--core=0", f"--fsize={MAX_OUTPUT}", "--nofile=1024",
        "/usr/bin/python3", "-Bsu", "main.py",
    ])
    return subprocess.Popen(
        cmd, cwd=root, env=env, stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True,
    )


def _watch(proc, cancel, log):
    # Bound both memory and the rate of log updates, including unterminated output.
    pending = b""
    window = time.monotonic()
    count = 0
    with selectors.DefaultSelector() as poller:
        poller.register(proc.stdout, selectors.EVENT_READ)
        while not cancel.is_set():
            if not poller.select(0.1):
                if proc.poll() is not None:
                    break
                continue
            chunk = os.read(proc.stdout.fileno(), 16384)
            if not chunk:
                break
            lines = (pending + chunk).split(b"\n")
            pending = lines.pop()[-2048:]
            if time.monotonic() - window >= 1:
                window, count = time.monotonic(), 0
            for line in lines:
                if count >= 40:
                    break
                if line.strip():
                    log(line[:1024].decode("utf-8", "replace").rstrip())
                    count += 1
    if pending.strip():
        log(pending.decode("utf-8", "replace"))
    while proc.poll() is None and not cancel.wait(0.1):
        pass


def _collect(directory, log):
    # Read only regular, flat files after the entire process namespace has exited.
    files, seen, total = {}, set(), 0
    for path in directory.iterdir():
        info = path.lstat()
        key = unicodedata.normalize("NFC", path.name).casefold()
        if (not valid_artifact(path.name) or key in seen or not stat.S_ISREG(info.st_mode)
                or info.st_nlink != 1 or total + info.st_size > MAX_OUTPUT or len(files) >= 64):
            log("跳过不支持或超出归档限制的输出文件")
            continue
        files[path.name] = path.read_bytes()
        total += info.st_size
        seen.add(key)
    result = None
    if "metrics.json" in files:
        try:
            if len(files["metrics.json"]) > 64 * 1024:
                raise ValueError()
            metrics = json.loads(files["metrics.json"])
            json.dumps(metrics, allow_nan=False, ensure_ascii=False).encode()
            result = metrics
        except (ValueError, RecursionError):
            log("metrics.json 格式无效或超出 64 KiB，已按普通文件归档")
    return result, files


def run(snapshot, cancel, log):
    with tempfile.TemporaryDirectory(prefix="rflyarm-project-") as tmp:
        root = Path(tmp)
        (root / "output").mkdir()
        for subdir in ("src", "config"):
            (root / "source" / subdir).mkdir(parents=True)
        for name, source in snapshot["files"].items():
            path = root / "source" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(source, encoding="utf-8")
        if cancel.is_set():
            return "cancelled", None, {}, "项目已停止"
        proc = _launch(root)
        try:
            _watch(proc, cancel, log)
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            proc.stdout.close()
        result, files = _collect(root / "output", log)
        if cancel.is_set():
            return "cancelled", result, files, "项目已停止"
        if proc.returncode:
            return "failed", result, files, f"项目退出码 {proc.returncode}，请查看运行日志"
        return "completed", result, files, None
