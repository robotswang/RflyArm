"""Test the authenticated local UI, approval rules and simulator isolation without Kit."""

from http.client import HTTPConnection
import json
import os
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
            env = p.call_args.kwargs["env"]
            assert not {"DISPLAY", "WAYLAND_DISPLAY", "DEEPSEEK_API_KEY"} & env.keys()
            assert env["ENABLE_CAMERAS"] == "1"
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


def test_server_protects_control_and_files(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "dummy-credential")
    with ConsoleServer(0) as server:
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
            assert send("/api/start", {}, Origin="http://other.example") == 403
            assert send("/api/start", {}, Host="other.example") == 403
            assert send("/api/confirm", dict(id="old", steps=[STEP])) == 400
            assert send("/api/confirm", dict(id="old")) == 409
            assert send("/api/clear", {}) == 204
            assert server.session.phase == "off"
        finally:
            server.shutdown()
            thread.join(2)
