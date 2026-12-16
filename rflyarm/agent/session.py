"""One local console owns one simulator. Chat, plans and ROS projects are distinct."""

from collections import deque
import logging
import os
from pathlib import Path
import secrets
import subprocess
import sys
import tempfile
import threading
import time

from rflyarm.agent import deepseek, projects
from rflyarm.agent.experiments import ExperimentStore, parse_script, proposed_files
from rflyarm.agent.plan import validate_steps
from rflyarm.core.assets import REPO_ROOT
from rflyarm.launch.process import stop_simulator


def start_simulator(preview):
    env = os.environ.copy()
    for key in ("DISPLAY", "WAYLAND_DISPLAY", "DEEPSEEK_API_KEY", "RFLYARM_ISAACLAB_BOOTSTRAPPED"):
        env.pop(key, None)
    env.update(
        RFLYARM_AGENT_PREVIEW=str(preview),
        ENABLE_CAMERAS="1",
        RFLYARM_ENABLE_CAMERAS="1",
        RFLYARM_ENABLE_LIDAR="1",
    )
    return subprocess.Popen(
        [sys.executable, str(REPO_ROOT / "run.py"), "sim", "--viz", "none"],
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
        self.experiments = ExperimentStore(REPO_ROOT / "experiments")
        self.logs = deque(maxlen=120)
        self.messages = deque(maxlen=60)
        self.dialogue = deque(maxlen=60)
        self.dialogue_busy = False
        self.running_project = None
        self._project_exited = False
        self.project_cancel = threading.Event()
        self.suggesting = threading.Lock()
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
            entry = dict(time=time.strftime("%H:%M:%S"), text=text, level=level)
            self.logs.append(entry)
            return entry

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
                dialogue_busy=self.dialogue_busy,
                running_project=self.running_project,
                feedback=self.feedback(),
                logs=list(self.logs),
                messages=list(self.messages),
                dialogue=list(self.dialogue),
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
            self.log("启动 Isaac Sim，加载双路 RGB-D、激光雷达和第三人称相机")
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
            if self.busy == "planning":
                self.busy = ""
            if self.pending:
                self.discard("停止仿真，计划已取消")
            self.cancel.set()
            self.project_cancel.set()
            if self.phase not in ("off", "stopping"):
                self.phase = "stopping"
                self.log("停止仿真，撤销未执行计划")

    def close(self):
        with self.lock:
            self.closed = True
            self.stop()
        if self.sim_thread:
            self.sim_thread.join()

    def chat(self, text, *, dialogue=False):
        if not isinstance(text, str) or not 1 <= len(text.strip()) <= 1500:
            raise ValueError("请输入 1 至 1500 字的消息")
        text = text.strip()
        with self.lock:
            if self.closed or (self.dialogue_busy if dialogue else self.busy):
                raise ValueError("请等待当前任务结束")
            if dialogue:
                history = [m for m in self.dialogue if m["role"] in ("user", "assistant")]
                self.dialogue.append(dict(role="user", content=text))
                self.dialogue_busy = True
                worker(self._ask, None, text, history, None, None)
                return
            self.request_id += 1
            if self.pending:
                self.discard("新请求已撤销上一份计划")
            history = [
                dict(role="user" if m["role"] == "user" else "assistant", content=m["content"])
                for m in self.messages
            ]
            self.message("user", text)
            self.busy = "planning"
            worker(self._ask, self.request_id, text, history, self.feedback(), self.result)

    def _ask(self, request_id, text, history, state, result):
        try:
            if state is None:
                reply, tokens = deepseek.converse(text, history, self._api_key)
            else:
                reply, steps, tokens = deepseek.ask(text, history, state, result, self._api_key)
        except (deepseek.ModelError, ValueError) as exc:
            error = str(exc)
        except Exception:
            error = "请求处理失败，请检查本地配置后重试"
        else:
            error = None
        with self.lock:
            if state is None:
                self.dialogue_busy = False
                if self.closed:
                    return
                if error:
                    self.dialogue.append(dict(role="error", content=error))
                else:
                    self.tokens += tokens
                    self.dialogue.append(dict(role="assistant", content=reply))
                return
            if request_id != self.request_id:
                return
            self.busy = ""
            if error:
                self.message("error", error)
                self.log(error, "error")
                return
            self.tokens += tokens
            if steps:
                self._propose(steps, state)
            self.message("assistant", reply, steps=steps)

    def _propose(self, steps, state, **source):
        self.pending = dict(
            id=secrets.token_urlsafe(16),
            steps=steps,
            active=state["active"],
            expires=time.monotonic() + 300,
            **source,
        )
        self.log(f"收到 {len(steps)} 步实验计划，等待确认")

    def save_experiment(self, name, script, revision):
        with self.lock:
            saved = self.experiments.save(name, script, revision)
            if (self.pending and self.pending.get("experiment") == name
                    and self.pending["revision"] != saved["revision"]):
                self.discard("脚本已更新，请重新预览")
            return saved

    def preview_experiment(self, name, revision):
        with self.lock:
            if self.busy or self.closed:
                raise ValueError("请等待当前任务结束")
            snapshot = self.experiments.snapshot(name, revision)
            state = self.feedback()
            if not state["ready"]:
                raise ValueError("请先启动仿真并等待 ROS 2 连接")
            steps = parse_script(snapshot["script"], active=state["active"])
            if self.pending:
                self.discard("脚本预览已替换上一份计划")
            self._propose(steps, state, experiment=name, revision=revision)
            self.message("assistant", f"实验「{name}」已通过检查，请核对动作后执行。", steps=steps)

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
            snapshot = None
            if "experiment" in self.pending:
                try:
                    snapshot = self.experiments.snapshot(
                        self.pending["experiment"], self.pending["revision"]
                    )
                except (OSError, ValueError):
                    self.discard("无法核对脚本版本，请重新打开实验并预览")
                    raise
            self.pending = None
            self.busy = "executing"
            self.log("已确认，开始执行实验")
            self.action_thread = worker(self._execute, steps, snapshot)

    def _execute(self, steps, snapshot):
        # Keep the approved script and only this run's events, even if the editor saves again.
        events = []
        result = error = None
        status = "completed"

        def record_step(text):
            events.append(self.log(text))

        try:
            result = self.controller.execute(steps, self.cancel, record_step if snapshot else self.log)
        except Exception as exc:
            with self.lock:
                cancelled = self.cancel.is_set()
                status = "cancelled" if cancelled else "failed"
                error = "实验已中止" if cancelled else f"实验中止 · {exc}"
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
                try:
                    if snapshot:
                        run_id = self.experiments.record(
                            snapshot, status=status, steps=steps, result=result, logs=events, error=error
                        )
                        self.log(f"已保存至 experiments/{snapshot['name']}/runs/{run_id}", "ok")
                        self.message("notice", f"已保存到「{snapshot['name']}」的运行记录")
                except (OSError, ValueError) as exc:
                    self.message("error", "运行记录保存失败，请检查实验目录和磁盘空间")
                    self.log(f"运行记录保存失败 · {exc}", "error")
                finally:
                    self.busy = ""

    def suggest_code(self, name, path, source, instruction):
        if not self.suggesting.acquire(blocking=False):
            raise ValueError("正在生成修改建议，请稍候")
        try:
            if self.experiments.open(name).get("kind") != "ros2":
                raise ValueError("请先打开 ROS 2 项目")
            code, tokens = deepseek.suggest(path, source, instruction, self._api_key)
            with self.lock:
                self.tokens += tokens
            return {"source": code}
        finally:
            self.suggesting.release()

    def project_chat(self, name, revision, instruction, history):
        if not isinstance(instruction, str) or not instruction.strip() or len(instruction) > 4000:
            raise ValueError("请输入 1 至 4000 字的项目要求")
        if not isinstance(history, list) or any(
            not isinstance(item, dict) or item.keys() != {"role", "content"}
            or item["role"] not in ("user", "assistant")
            or not isinstance(item["content"], str) or not item["content"].strip()
            or len(item["content"]) > 8192
            for item in history
        ):
            raise ValueError("项目对话记录无效")
        if not self.suggesting.acquire(blocking=False):
            raise ValueError("正在生成修改建议，请稍候")
        try:
            with self.lock:
                if self.closed:
                    raise ValueError("控制台已关闭")
                snapshot = self.experiments.project_snapshot(name, revision)
            files = snapshot["files"]
            context = projects.project_context(instruction, files)
            reply, changes, tokens = deepseek.project_chat(
                name, files, instruction.strip(), history[-6:], context, self._api_key
            )
            with self.lock:
                self.tokens += tokens
                # A different tab may have saved while the model was replying.
                self.experiments.project_snapshot(name, revision)
            return dict(reply=reply, files=proposed_files(snapshot, changes), tokens=tokens)
        finally:
            self.suggesting.release()

    def run_project(self, name, revision):
        with self.lock:
            if self.closed or self.busy:
                raise ValueError("请等待当前任务结束")
            if not self.feedback()["ready"]:
                raise ValueError("请等待仿真和 ROS 2 反馈就绪")
            snapshot = self.experiments.project_snapshot(name, revision)
            if not snapshot["files"]["main.py"].strip():
                raise ValueError("main.py 为空，请先编写并保存项目入口")
            if self.pending:
                self.discard("已切换至项目控制，先前的计划已撤销")
            self.project_cancel = threading.Event()
            self._project_exited = False
            self.running_project = name
            self.busy = "project"
            self.result = None
            self.log(f"运行 ROS 2 项目「{name}」，对话控制已暂停")
            self.action_thread = worker(self._run_project, snapshot)

    def stop_project(self, name):
        with self.lock:
            if not self.running_project or name != self.running_project:
                raise ValueError("该项目当前未运行")
            if self.project_cancel.is_set():
                return
            if self._project_exited:
                raise ValueError("项目已退出，正在保存运行记录")
            self.project_cancel.set()
            self.log(f"正在停止项目「{name}」")
            try:
                self.controller.request_project_brake()
            except Exception as exc:
                self.log(f"首次制动请求失败，将在项目进程退出后重试 · {exc}", "error")

    def _run_project(self, snapshot):
        name = snapshot["name"]
        events = deque(maxlen=120)
        result, artifacts = None, {}

        def output(text):
            events.append(self.log(text[:512]))

        acquired = False
        try:
            self.controller.set_project_control(True)
            acquired = True
            status, result, artifacts, error = projects.run(snapshot, self.project_cancel, output)
        except Exception as exc:
            status = "cancelled" if self.project_cancel.is_set() else "failed"
            error = f"运行中断 · {exc}"
        with self.lock:
            self._project_exited = True
            if self.project_cancel.is_set() and status == "completed":
                status, error = "cancelled", "项目已停止"
        if acquired:
            try:
                if status != "completed" and not self.cancel.is_set():
                    self.controller.brake_project(self.cancel, output)
            except Exception as exc:
                if not self.cancel.is_set():
                    status = "failed"
                    error = f"{error or '项目中断'} · 无法确认悬停，正在停止仿真 · {exc}"
                    self.stop()
            finally:
                try:
                    self.controller.set_project_control(False)
                except Exception as exc:
                    status, error = "failed", f"控制权交还失败，正在停止仿真 · {exc}"
                    self.stop()
        try:
            run_id = self.experiments.record_project(
                snapshot, status=status, result=result, logs=list(events),
                error=error, artifacts=artifacts,
            )
            description = {"completed": "已完成", "failed": "运行失败", "cancelled": "已停止"}[status]
            level = "error" if status == "failed" else "ok"
            if error:
                self.log(error, level)
            self.log(f"项目「{name}」{description}，已归档至 runs/{run_id}", level)
            with self.lock:
                self.message("notice", f"项目「{name}」{description}，详情见运行记录。")
        except (OSError, ValueError) as exc:
            self.log(f"项目归档失败 · {exc}", "error")
            with self.lock:
                self.message("error", "项目归档失败，请检查目录和运行日志")
        finally:
            with self.lock:
                self.running_project = None
                self.busy = ""

    def clear(self, *, dialogue=False):
        with self.lock:
            busy = self.dialogue_busy if dialogue else self.busy
            if busy:
                raise ValueError("请等待当前任务结束")
            if dialogue:
                self.dialogue.clear()
                return
            self.messages.clear()
            self.pending = self.result = None
            self.log("已清空对话和待确认计划")
