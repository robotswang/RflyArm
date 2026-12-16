"""One local console owns one simulator. No model or browser supplies executable code."""

from collections import deque
import logging
import os
from pathlib import Path
import secrets
import subprocess
import tempfile
import threading
import time

from rflyarm.agent import deepseek
from rflyarm.agent.plan import validate_steps
from rflyarm.core.assets import REPO_ROOT
from rflyarm.launch.process import stop_simulator


def start_simulator(preview):
    env = os.environ.copy()
    for key in ("DISPLAY", "WAYLAND_DISPLAY", "DEEPSEEK_API_KEY", "RFLYARM_ISAACLAB_BOOTSTRAPPED"):
        env.pop(key, None)
    env.update(RFLYARM_AGENT_PREVIEW=str(preview), ENABLE_CAMERAS="1")
    return subprocess.Popen(
        [str(REPO_ROOT / "rfly"), "sim", "--viz", "none", "--no-cameras", "--no-lidar"],
        cwd=REPO_ROOT,
        env=env,
        start_new_session=True,
    )


def worker(fn, *args):
    thread = threading.Thread(target=fn, args=args, daemon=True, name=fn.__name__)
    thread.start()
    return thread


class Session:
    def __init__(self, api_key=None):
        self._api_key = api_key
        self.lock = threading.RLock()
        self.logs = deque(maxlen=120)
        self.messages = deque(maxlen=60)
        self.phase = "off"
        self.busy = ""
        self.pending = self.result = self.controller = self.preview = None
        self.sim_thread = self.action_thread = None
        self.cancel = threading.Event()
        self.request_id = self.tokens = 0
        self.last_visit = time.monotonic()
        self.closed = False
        self.log("本地控制台已就绪，仅连接独立仿真域")

    def log(self, text, level="info"):
        with self.lock:
            self.logs.append(dict(time=time.strftime("%H:%M:%S"), text=text, level=level))

    def message(self, role, content, **fields):
        self.messages.append(dict(role=role, content=content, **fields))

    def feedback(self):
        if self.phase == "ready" and self.controller:
            return self.controller.snapshot()
        return {"ready": False}

    def state(self):
        with self.lock:
            self.last_visit = time.monotonic()
            if self.pending and self.last_visit > self.pending["expires"]:
                self.discard("计划已超过 5 分钟，请重新生成")
            return dict(
                phase=self.phase,
                busy=self.busy,
                feedback=self.feedback(),
                logs=list(self.logs),
                messages=list(self.messages),
                pending=self.pending,
                result=self.result,
                tokens=self.tokens,
                model=deepseek.MODEL,
            )

    def frame(self):
        with self.lock:
            path = self.preview
        try:
            if path and time.time() - path.stat().st_mtime < 3:
                return path.read_bytes()
        except FileNotFoundError:
            pass
        return None

    def start(self):
        with self.lock:
            if self.phase != "off" or self.closed:
                raise ValueError("仿真正在运行或清理中")
            self.cancel = threading.Event()
            self.result = self.pending = None
            self.phase = "starting"
            self.last_visit = time.monotonic()
            self.log("启动 Isaac Sim，正在加载场景和第三人称相机")
            self.sim_thread = worker(self._simulate)

    def _simulate(self):
        sim = controller = None
        try:
            from rflyarm.agent.control import Controller

            with tempfile.TemporaryDirectory(prefix="rflyarm-console-") as directory:
                try:
                    controller = Controller()
                    if self.cancel.is_set():
                        return
                    self.preview = Path(directory) / "preview.jpg"
                    sim = start_simulator(self.preview)
                    deadline = time.monotonic() + 180
                    while not self.cancel.wait(0.2):
                        if sim.poll() is not None:
                            raise RuntimeError(
                                f"仿真进程已退出（{sim.returncode}），请检查启动终端"
                            )
                        now = time.monotonic()
                        if now - self.last_visit > 120:
                            self.log("控制台超过两分钟无连接，释放仿真资源")
                            break
                        if self.phase == "starting":
                            if now > deadline:
                                raise RuntimeError("仿真启动超时，请检查 ROS 2 和渲染环境")
                            if controller.snapshot()["ready"] and self.frame():
                                with self.lock:
                                    if not self.cancel.is_set():
                                        self.controller = controller
                                        self.phase = "ready"
                                        self.log("已连接 ROS 2，仿真反馈和画面就绪", "ok")
                finally:
                    self.stop()
                    stop_simulator(sim)
                    if self.action_thread:
                        self.action_thread.join()
                    if controller:
                        controller.close()
        except Exception as exc:
            self.log(f"仿真异常 · {exc}", "error")
            logging.exception("Simulation failed")
        finally:
            with self.lock:
                self.preview = self.controller = None
                self.phase = "off"
                self.log("仿真已停止")

    def stop(self):
        with self.lock:
            self.request_id += 1
            if self.pending:
                self.discard("停止仿真，计划已取消")
            self.cancel.set()
            if self.busy == "planning":
                self.busy = ""
            if self.phase not in ("off", "stopping"):
                self.phase = "stopping"
                self.log("停止仿真，撤销未执行计划")

    def close(self):
        with self.lock:
            self.closed = True
            self.stop()
        if self.sim_thread:
            self.sim_thread.join()

    def chat(self, text):
        if not isinstance(text, str) or not 1 <= len(text.strip()) <= 1500:
            raise ValueError("请输入 1 至 1500 字的实验需求")
        with self.lock:
            if self.busy or self.closed:
                raise ValueError("请等待当前任务结束")
            if self.pending:
                self.discard("新请求已撤销上一份计划")
            history = [
                dict(role="user" if m["role"] == "user" else "assistant", content=m["content"])
                for m in self.messages
            ]
            self.message("user", text.strip())
            self.busy = "planning"
            self.request_id += 1
            worker(self._ask, self.request_id, text.strip(), history, self.feedback(), self.result)

    def _ask(self, request_id, text, history, state, result):
        try:
            reply, steps, tokens = deepseek.ask(text, history, state, result, self._api_key)
        except (deepseek.ModelError, ValueError) as exc:
            error = str(exc)
        except Exception:
            error = "请求处理失败，请检查本地配置后重试"
        else:
            error = None
        with self.lock:
            if request_id != self.request_id:
                return
            self.busy = ""
            if error:
                self.message("error", error)
                self.log(error, "error")
                return
            self.tokens += tokens
            if steps:
                self.pending = dict(
                    id=secrets.token_urlsafe(16),
                    steps=steps,
                    active=state["active"],
                    expires=time.monotonic() + 300,
                )
                self.log(f"收到 {len(steps)} 步实验计划，等待确认")
            self.message("assistant", reply, steps=steps)

    def discard(self, reason="已取消计划"):
        self.pending = None
        self.message("notice", reason)
        self.log(reason)

    def decide(self, plan_id, *, execute):
        with self.lock:
            if not self.pending or self.pending["id"] != plan_id or self.busy:
                raise ValueError("计划已失效")
            if not execute:
                self.discard()
                return
            state = self.feedback()
            if (
                not state["ready"]
                or time.monotonic() > self.pending["expires"]
                or state["active"] != self.pending["active"]
            ):
                self.discard("当前反馈或计划已失效，请重新生成")
                raise ValueError("无法执行已失效的计划")
            steps = validate_steps(self.pending["steps"], active=state["active"])
            self.pending = None
            self.busy = "executing"
            self.log("已确认，开始执行实验")
            self.action_thread = worker(self._execute, steps)

    def _execute(self, steps):
        try:
            result = self.controller.execute(steps, self.cancel, self.log)
        except Exception as exc:
            with self.lock:
                error = "实验已中止" if self.cancel.is_set() else f"实验中止 · {exc}"
                self.result = None
                self.message("error", error)
                self.log(error, "error")
                self.stop()
        else:
            with self.lock:
                self.result = result
                self.message("result", "实验完成", metrics=result)
                self.log(f"实验完成，用时 {result['duration_s']:.2f} 仿真秒", "ok")
        finally:
            with self.lock:
                self.busy = ""

    def clear(self):
        with self.lock:
            if self.busy:
                raise ValueError("请等待当前任务结束")
            self.messages.clear()
            self.pending = self.result = None
            self.log("已清空对话和待确认计划")
