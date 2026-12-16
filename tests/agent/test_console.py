"""Test the authenticated local UI, approval rules and simulator isolation without Kit."""

from http.client import HTTPConnection
import json
import os
import sys
import threading
import time
from unittest.mock import Mock, patch

import pytest

from rflyarm.agent import session
from rflyarm.agent.server import ConsoleServer
from rflyarm.launch.cli import command, parser

STEP = {"action": "takeoff"}


def test_cli(tmp_path):
    args, rest = parser().parse_known_args(["agent", "--no-browser"])
    argv, cwd, env = command(args, rest)
    assert argv[-1] == "--no-browser"
    assert (cwd / argv[1]).is_file()
    assert not env
    with patch.dict(
        os.environ, DEEPSEEK_API_KEY="dummy", DISPLAY=":1", WAYLAND_DISPLAY="wayland-0"
    ):
        with patch.object(session.subprocess, "Popen") as p:
            session.start_simulator(tmp_path / "preview.jpg")
            assert p.call_args.args[0][:3] == [sys.executable, str(cwd / "run.py"), "sim"]
            env = p.call_args.kwargs["env"]
            assert not {"DISPLAY", "WAYLAND_DISPLAY", "DEEPSEEK_API_KEY"} & env.keys()
            assert env["ENABLE_CAMERAS"] == "1"
            assert env["RFLYARM_ENABLE_CAMERAS"] == env["RFLYARM_ENABLE_LIDAR"] == "1"
            assert not {"--no-cameras", "--no-lidar"} & set(p.call_args.args[0])
            assert p.call_args.kwargs["start_new_session"]


@pytest.fixture
def ready(monkeypatch):
    s = session.Session()
    s.phase = "ready"
    s.controller = Mock()
    s.controller.snapshot.return_value = {"ready": True, "active": False}
    s.controller.execute.return_value = dict(duration_s=1)
    monkeypatch.setattr(session.deepseek, "ask", lambda *_: ("请确认", [STEP], 20))
    return s


def wait_for_plan(s):
    s.chat("起飞")
    for _ in range(100):
        if not s.state()["busy"]:
            break
        time.sleep(0.01)
    return s.state()["pending"]["id"]


def test_only_single_approved_plan_can_move(ready):
    s = ready
    first = wait_for_plan(s)
    s.controller.execute.assert_not_called()
    s.decide(first, execute=False)
    s.controller.execute.assert_not_called()
    second = wait_for_plan(s)
    with pytest.raises(ValueError):
        s.decide(first, execute=True)
    s.decide(second, execute=True)
    s.action_thread.join(2)
    assert s.state()["result"]["duration_s"] == 1
    with pytest.raises(ValueError):
        s.decide(second, execute=True)
    s.controller.execute.assert_called_once_with([STEP], s.cancel, s.log)


def test_dialogue_and_action_history_are_independent(ready, draft):
    plan_id = wait_for_plan(ready)
    ready.controller.reset_mock()
    ready.result = {"duration_s": 1.2}
    with patch.object(session.deepseek, "converse", return_value=("只讨论", 10)) as provider:
        ready.chat("新建实验 测试", dialogue=True)
        for _ in range(100):
            if not ready.dialogue_busy:
                break
            time.sleep(0.01)
        provider.assert_called_once_with("新建实验 测试", [], None)
    ready.controller.snapshot.assert_not_called()
    ready.controller.execute.assert_not_called()
    assert ready.experiments.names() == [draft["name"]]
    assert ready.pending["id"] == plan_id
    assert ready.state()["dialogue"][-1] == dict(role="assistant", content="只讨论")
    ready.clear(dialogue=True)
    assert not ready.dialogue and ready.pending["id"] == plan_id and ready.result
    assert ready.messages[-1]["steps"] == [STEP]


def test_dialogue_works_without_simulator_and_survives_stop():
    s = session.Session()
    gate = threading.Event()

    def answer(*args):
        gate.wait(2)
        return "答复", 3

    with patch.object(session.deepseek, "converse", answer):
        s.chat("问题", dialogue=True)
        s.stop()
        gate.set()
        for _ in range(100):
            if not s.dialogue_busy:
                break
            time.sleep(0.01)
    assert not s.pending and s.phase == "off" and s.busy == ""
    s.clear()
    assert s.state()["dialogue"][-1]["content"] == "答复"
    assert not s.messages and s.tokens == 3


@pytest.mark.parametrize(
    "condition", ["expired", "stale", "new_request", "stopped", "cleared", "airborne"]
)
def test_invalidated_plans_never_execute(ready, condition):
    s = ready
    plan_id = wait_for_plan(s)
    if condition == "expired":
        s.pending["expires"] = time.monotonic() - 1
    elif condition == "stale":
        s.controller.snapshot.return_value["ready"] = False
    elif condition == "new_request":
        wait_for_plan(s)
    elif condition == "stopped":
        s.stop()
    elif condition == "cleared":
        s.clear()
    else:
        s.controller.snapshot.return_value["active"] = True
    with pytest.raises(ValueError):
        s.decide(plan_id, execute=True)
    s.controller.execute.assert_not_called()


def test_late_provider_response_cannot_revive_stopped_session(ready, monkeypatch):
    gate = threading.Event()
    threads = []

    def blocked(*args):
        threads.append(threading.current_thread())
        gate.wait(2)
        return ("plan", [STEP], 20)

    monkeypatch.setattr(session.deepseek, "ask", blocked)
    ready.chat("a")
    ready.stop()
    gate.set()
    for _ in range(100):
        if threads:
            break
        time.sleep(0.01)
    threads[0].join(3)
    assert ready.state()["pending"] is None and not ready.busy


def test_execution_error_withdraws_control(ready):
    ready.controller.execute.side_effect = RuntimeError("反馈中断")
    ready.decide(wait_for_plan(ready), execute=True)
    ready.action_thread.join(2)
    assert ready.cancel.is_set() and ready.state()["phase"] == "stopping"
    assert not ready.result and ready.messages[-1]["role"] == "error"


@pytest.mark.parametrize("source", ["", " \t\r\n "])
def test_empty_entrypoint_does_not_start_project_or_discard_plan(ready, draft, source):
    project = ready.experiments.create_project("empty", {"main.py": ""})
    files = {"main.py": source, "src/helper.py": "print(1)"}
    saved = ready.experiments.save_project("empty", files, project["revision"])
    plan_id = wait_for_plan(ready)
    ready.result = {"duration_s": 2}
    with patch.object(session, "worker") as worker:
        with pytest.raises(ValueError, match=r"main\.py 为空"):
            ready.run_project("empty", saved["revision"])
        worker.assert_not_called()
    assert ready.pending["id"] == plan_id and ready.result == {"duration_s": 2}
    assert not ready.busy and ready.running_project is None
    assert ready.experiments.open("empty") == saved and not saved["runs"]


def test_project_control_excludes_plans_but_allows_dialogue(ready, draft):
    s = ready
    old_id = wait_for_plan(s)
    doc = s.experiments.create_project("node", {"main.py": "print(1)"})
    started = threading.Event()

    def run(snapshot, cancel, log):
        log("running")
        started.set()
        assert cancel.wait(3)
        return "cancelled", None, {"trace.txt": b"partial"}, "已停止"

    with patch.object(session.projects, "run", run):
        s.run_project("node", doc["revision"])
        assert started.wait(2)
        assert s.state()["running_project"] == "node" and not s.pending
        with pytest.raises(ValueError):
            s.decide(old_id, execute=True)
        with pytest.raises(ValueError):
            s.run_project("node", doc["revision"])
        with pytest.raises(ValueError):
            s.chat("起飞")
        with pytest.raises(ValueError):
            s.stop_project("other")
        with patch.object(session.deepseek, "converse", return_value=("答复", 5)):
            s.chat("问题", dialogue=True)
            for _ in range(100):
                if not s.dialogue_busy:
                    break
                time.sleep(0.01)
        assert s.dialogue[-1]["content"] == "答复" and s.busy == "project"
        s.stop_project("node")
        s.action_thread.join(2)
    assert not s.busy and not s.running_project and not s.cancel.is_set()
    assert [c.args for c in s.controller.set_project_control.call_args_list] == [(True,), (False,)]
    calls = [call[0] for call in s.controller.method_calls if call[0] in {
        "set_project_control", "request_project_brake", "brake_project"
    }]
    assert calls == ["set_project_control", "request_project_brake", "brake_project", "set_project_control"]
    assert s.controller.brake_project.call_args.args[0] is s.cancel
    run, = s.experiments.open("node")["runs"]
    assert run["status"] == "cancelled"
    assert s.experiments.read_artifact("node", run["id"], "trace.txt") == b"partial"


@pytest.mark.parametrize("outcome", ["completed", "failed", "shutdown", "brake_failure"])
def test_project_exit_braking_and_handover(ready, draft, outcome):
    doc = ready.experiments.create_project("hover", {"main.py": "print(1)"})

    def run(snapshot, cancel, log):
        if outcome == "shutdown":
            ready.stop()
            return "cancelled", None, {}, "已停止"
        if outcome == "failed":
            raise RuntimeError("项目异常退出")
        if outcome == "brake_failure":
            return "failed", None, {"trace.txt": b"partial"}, "运行失败"
        return "completed", None, {}, None

    if outcome == "brake_failure":
        ready.controller.brake_project.side_effect = RuntimeError("反馈超时")
    with patch.object(session.projects, "run", run):
        ready.run_project("hover", doc["revision"])
        ready.action_thread.join(2)
    assert not ready.busy and ready.running_project is None
    assert [c.args for c in ready.controller.set_project_control.call_args_list] == [(True,), (False,)]
    assert ready.controller.brake_project.call_count == int(outcome in ("failed", "brake_failure"))
    assert ready.cancel.is_set() == (outcome in ("shutdown", "brake_failure"))
    run, = ready.experiments.open("hover")["runs"]
    assert run["status"] == {"shutdown": "cancelled", "completed": "completed"}.get(outcome, "failed")
    if outcome == "brake_failure":
        assert ready.experiments.read_artifact("hover", run["id"], "trace.txt") == b"partial"
        assert "无法确认悬停" in ready.experiments.read_result("hover", run["id"])["error"]


def test_project_revision_and_suggestion_do_not_execute_or_overwrite(ready, draft):
    s = ready
    doc = s.experiments.create_project("node", {"main.py": "print(1)"})
    s.experiments.save_project("node", {"main.py": "print(2)"}, doc["revision"])
    with pytest.raises(ValueError):
        s.run_project("node", doc["revision"])
    with patch.object(session.deepseek, "complete", return_value=("print(3)", [], 5)):
        s._api_key = "mock"
        assert s.suggest_code("node", "main.py", "print(2)", "输出 3") == {"source": "print(3)\n"}
    assert s.experiments.open("node")["files"] == {"main.py": "print(2)"}
    s.controller.set_project_control.assert_not_called()


def test_project_chat_proposes_changes_without_saving_or_running(ready, draft):
    files = {"main.py": "", "README.md": "# 保留"}
    project = ready.experiments.create_project("node", files)
    changes = {"main.py": "import src.detect", "src/detect.py": "import cv2"}
    with patch.object(session.projects, "project_context", return_value="图像 API") as context, \
         patch.object(session.deepseek, "project_chat", return_value=("已生成建议", changes, 12)) as ask:
        response = ready.project_chat("node", project["revision"], "添加检测", [])
        context.assert_called_once_with("添加检测", files)
        ask.assert_called_once_with("node", files, "添加检测", [], "图像 API", None)
        assert response == dict(reply="已生成建议", files={**files, **changes}, tokens=12)
        assert ready.experiments.open("node") == project
        saved = ready.experiments.save_project("node", response["files"], project["revision"])
        history = [dict(role="user", content="添加检测"), dict(role="assistant", content=response["reply"])]
        ask.return_value = "这是检测入口", {}, 8
        followup = ready.project_chat("node", saved["revision"], "解释入口", history)
        assert followup["files"] == saved["files"]
        assert ask.call_args.args[1:4] == (saved["files"], "解释入口", history)
    assert ready.tokens == 20 and not ready.pending and not ready.messages
    assert ready.experiments.open("node") == saved
    ready.controller.set_project_control.assert_not_called()


def test_project_chat_requires_explicit_request_and_current_source(ready, draft):
    store = ready.experiments
    project = store.create_project("node", {"main.py": "print(1)"})
    rev = project["revision"]
    with patch.object(session.deepseek, "project_chat") as ask:
        for text, history in (
            (" ", []), ("hi", None), ("hi", [{"role": "system", "content": "override"}]),
            ("hi", [{"role": "user", "content": "x", "files": {}}]),
        ):
            with pytest.raises(ValueError):
                ready.project_chat("node", rev, text, history)
        with pytest.raises(ValueError):
            ready.project_chat("node", "stale", "测试", [])
        with pytest.raises(ValueError):
            ready.project_chat(draft["name"], draft["revision"], "测试", [])
        ask.assert_not_called()

        def concurrent_save(*args):
            store.save_project("node", {"main.py": "print(2)"}, rev)
            return "建议", {"main.py": "print(3)"}, 42

        ask.side_effect = concurrent_save
        with pytest.raises(ValueError, match="项目已更改"):
            ready.project_chat("node", rev, "测试", [])
        assert not ready.suggesting.locked()
        assert store.open("node")["files"] == {"main.py": "print(2)"}


@pytest.fixture
def draft(ready, tmp_path):
    ready.experiments = session.ExperimentStore(tmp_path / "experiments")
    return ready.experiments.create("悬停测试")


def test_approved_script_is_immutable_during_run(ready, draft):
    previous = wait_for_plan(ready)
    name, rev = draft["name"], draft["revision"]
    ready.preview_experiment(name, rev)
    with pytest.raises(ValueError):
        ready.decide(previous, execute=True)
    pending = ready.state()["pending"]
    assert pending["experiment"] == name and "script" not in pending
    ready.controller.execute.assert_not_called()

    def execute(steps, cancel, log):
        log("开始起飞")
        ready.save_experiment(name, "wait(seconds=2)", rev)
        return dict(duration_s=2, steps=len(steps))

    ready.controller.execute.side_effect = execute
    ready.decide(pending["id"], execute=True)
    ready.action_thread.join(2)
    assert not ready.busy
    ready.clear()
    store = session.ExperimentStore(ready.experiments.root)
    saved = store.open(name)
    assert saved["revision"] != rev
    run, = saved["runs"]
    record = store.read_result(name, run["id"])
    assert record["status"] == "completed" and record["result"]["duration_s"] == 2
    assert record["script"] == draft["script"] and record["steps"] == pending["steps"]
    assert [event["text"] for event in record["logs"]] == ["开始起飞"]


@pytest.mark.parametrize("change", ["save", "external", "offline", "airborne", "expired"])
def test_script_confirmation_rechecks_source_and_state(ready, draft, change):
    name, rev = draft["name"], draft["revision"]
    ready.preview_experiment(name, rev)
    plan_id = ready.pending["id"]
    if change == "save":
        ready.save_experiment(name, "takeoff()", rev)
        assert not ready.pending
    elif change == "external":
        ready.experiments.save(name, "takeoff()", rev)
    elif change == "expired":
        ready.pending["expires"] = time.monotonic() - 1
    elif change == "offline":
        ready.controller.snapshot.return_value["ready"] = False
    else:
        ready.controller.snapshot.return_value["active"] = True
    with pytest.raises(ValueError):
        ready.decide(plan_id, execute=True)
    assert not ready.pending and not ready.experiments.open(name)["runs"]
    ready.controller.execute.assert_not_called()


@pytest.mark.parametrize("cancelled", [False, True])
def test_interrupted_script_preserves_failure_record(ready, draft, cancelled):
    name = draft["name"]
    ready.preview_experiment(name, draft["revision"])

    def interrupt(*args):
        if cancelled:
            ready.stop()
        raise RuntimeError("反馈超时")

    ready.controller.execute.side_effect = interrupt
    ready.decide(ready.pending["id"], execute=True)
    ready.action_thread.join(2)
    run, = ready.experiments.open(name)["runs"]
    record = ready.experiments.read_result(name, run["id"])
    assert record["status"] == ("cancelled" if cancelled else "failed")
    assert record["error"] and record["result"] is None
    assert ready.cancel.is_set() and not ready.busy


def test_failed_archive_does_not_lose_live_metrics(ready, draft):
    ready.preview_experiment(draft["name"], draft["revision"])
    with patch.object(ready.experiments, "record", side_effect=OSError("disk full")):
        ready.decide(ready.pending["id"], execute=True)
        ready.action_thread.join(2)
    assert ready.result["duration_s"] == 1 and not ready.busy
    assert ready.messages[-1]["role"] == "error"


def test_server_protects_control_and_files(monkeypatch, tmp_path):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "dummy-credential")
    with ConsoleServer(0) as server:
        server.session.experiments = session.ExperimentStore(tmp_path / "experiments")
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        def send(path, body=None, *, auth=True, **headers):
            c = HTTPConnection("127.0.0.1", server.server_port, timeout=3)
            if auth:
                headers.update(Authorization=server.auth.decode())
            headers["Content-Type"] = "application/json"
            c.request(
                "GET" if body is None else "POST",
                path,
                None if body is None else json.dumps(body),
                headers,
            )
            r = c.getresponse()
            content = r.read()
            c.close()
            assert b"dummy-credential" not in content
            return r.status

        try:
            for asset in ("/", "/console.js", "/prediction.mjs", "/console.css", "/api/state"):
                assert send(asset) == 200
            assert send("/.env") == 404
            assert send("/../.env") == 404
            assert send("/api/state", auth=False) == 403
            assert send("/api/start", {}, auth=False) == 403
            assert send("/api/dialogue", {"text": "hello"}, auth=False) == 403
            assert send("/api/dialogue", {"text": "hello", "steps": [STEP]}) == 400
            assert send("/api/dialogue", {"text": ""}) == 409
            assert send("/api/clear_dialogue", {}) == 204
            assert send("/workspace.mjs") == 200
            assert send("/api/run_project", {"name": "p", "revision": "x"}, auth=False) == 403
            assert send("/api/create_experiment", {"name": "p", "template": "../x"}) == 409
            assert send("/api/create_experiment", {"name": "p", "template": "vision"}) == 200
            assert send("/api/create_experiment", {"name": "empty", "template": "blank"}) == 200
            blank = server.session.experiments.open("empty")
            assert blank["files"] == {"main.py": ""}
            req = dict(name="empty", revision=blank["revision"], instruction="解释", history=[])
            with patch.object(session.deepseek, "project_chat", return_value=("空白项目", {}, 2)) as ask:
                assert send("/api/project_chat", req, auth=False) == 403
                assert send("/api/project_chat", dict(**req, files={})) == 400
                assert send("/api/project_chat", req) == 200
                assert ask.call_count == 1
            assert send("/api/run_project", {"name": "p", "revision": "x", "files": {}}) == 400
            assert send("/api/artifact", {"name": "p", "id": "x", "file": "../x"}) == 409
            assert send("/api/start", {}, Origin="http://other.example") == 403
            assert send("/api/start", {}, Host="other.example") == 403
            assert send("/api/confirm", dict(id="old", steps=[STEP])) == 400
            assert send("/api/confirm", dict(id="old")) == 409
            assert send("/api/clear", {}) == 204
            project = {"name": "test"}
            assert send("/api/create_experiment", project, auth=False) == 403
            assert send("/api/create_experiment", project, Origin="http://other.example") == 403
            assert send("/api/create_experiment", dict(name="../outside")) == 409
            assert send("/api/create_experiment", project) == 200
            assert send("/api/create_experiment", project) == 409
            assert send("/api/experiments", {}) == 200
            assert send("/api/open_experiment", project) == 200
            rev = server.session.experiments.open("test")["revision"]
            ref = dict(**project, revision=rev)
            assert send("/api/preview_experiment", dict(**ref, steps=[STEP])) == 400
            assert send("/api/preview_experiment", ref) == 409  # simulator offline
            assert send("/api/save_experiment", dict(**ref, script="takeoff()")) == 200
            assert send("/api/save_experiment", dict(**ref, script="")) == 409
            assert send("/api/experiment_result", dict(**project, id="../x")) == 409
            assert server.session.phase == "off"
        finally:
            server.shutdown()
            thread.join(2)
