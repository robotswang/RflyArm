"""Offline tests. Never open a network connection to DeepSeek or read real credentials."""

import json
from unittest.mock import patch

import pytest

from rflyarm.agent import deepseek
from rflyarm.agent.plan import validate_steps

FLY = {"action": "takeoff"}
MOVE = {"action": "move_to", "x": 0, "y": -1, "z": 1.3}


@pytest.mark.parametrize(
    "steps",
    [
        None,
        [],
        [None],
        [{"action": "publish"}],
        [dict(FLY, foo=True)],
        [FLY, FLY],
        [MOVE],
        [FLY, dict(MOVE, z=True)],
        [FLY, dict(MOVE, z="1.0")],
        [FLY, dict(MOVE, y=-2)],
        [FLY, dict(MOVE, z=float("nan"))],
        [FLY, dict(MOVE, x=float("inf"))],
        [{"action": "hold", "seconds": 0}],
        [{"action": "hold", "seconds": 1}] * 13,
        [{"action": "gripper", "value": 1.01}],
        [{"action": "move_to", "x": 0}],
    ],
)
def test_reject_untrusted_plans(steps):
    with pytest.raises(ValueError):
        validate_steps(steps, active=False)


def test_valid_plan_is_a_private_copy():
    raw = [FLY, MOVE.copy(), {"action": "gripper", "value": 0}, {"action": "hold", "seconds": 2}]
    result = validate_steps(raw, active=False)
    assert result == raw and result[1] is not raw[1]
    with pytest.raises(ValueError):
        validate_steps([FLY], active=True)


def test_read_key_does_not_execute_configuration(tmp_path, monkeypatch):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    path = tmp_path / "credential"
    path.write_text('UNUSED=$(exit 1)\nDEEPSEEK_API_KEY="dummy"\n')
    path.chmod(0o644)
    with pytest.raises(deepseek.ModelError):
        deepseek.read_key(path)
    path.chmod(0o600)
    assert deepseek.read_key(path) == "dummy"
    link = tmp_path / "redirect"
    link.symlink_to(path)
    with pytest.raises(deepseek.ModelError):
        deepseek.read_key(link)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "other")
    assert deepseek.read_key(path) == "other"


def mock_response(data, reason="stop"):
    choice = dict(message=dict(content=json.dumps(data)), finish_reason=reason)
    return json.dumps(dict(choices=[choice], usage=dict(total_tokens=42))).encode()


@pytest.fixture
def conn(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "dummy-credential")
    with patch.object(deepseek, "HTTPSConnection") as https:
        https.return_value.getresponse.return_value.status = 200
        yield https


def test_only_flash_and_latest_status(conn):
    client = conn.return_value
    client.getresponse.return_value.read.return_value = mock_response(
        {"reply": "计划", "steps": [FLY]}
    )
    history = [{"role": "user", "content": str(i)} for i in range(10)]
    assert deepseek.ask("起飞", history, {"ready": True}, None) == ("计划", [FLY], 42)
    conn.assert_called_once_with("api.deepseek.com", timeout=35)
    assert client.request.call_args.args == ("POST", "/chat/completions")
    body = client.request.call_args.kwargs["body"]
    assert b"dummy-credential" not in body
    data = json.loads(body)
    assert data["model"] == "deepseek-flash"
    assert data["messages"][1:-1] == history[-8:]
    assert json.loads(data["messages"][-1]["content"])["state"]["ready"]
    assert client.close.called


def test_dialogue_treats_plan_shaped_output_as_plain_text(conn):
    client = conn.return_value
    text = json.dumps({"reply": "ok", "steps": [FLY]})
    client.getresponse.return_value.read.return_value = mock_response(json.loads(text))
    history = [dict(role="user", content=str(i)) for i in range(10)]
    assert deepseek.converse("hello", history) == (text, 42)
    data = json.loads(client.request.call_args.kwargs["body"])
    assert data["messages"][0]["content"] == deepseek.DIALOGUE_SYSTEM
    assert data["messages"][1:-1] == history[-8:]
    assert data["messages"][-1] == {"role": "user", "content": "hello"}
    assert data["response_format"] == {"type": "text"}


def test_project_chat_sends_only_context_history_and_saved_files(conn):
    client = conn.return_value
    changes = {"main.py": "import src.map", "src/map.py": "# 地图"}
    client.getresponse.return_value.read.return_value = mock_response(
        {"reply": "可预览修改", "files": changes}
    )
    history = [dict(role="user", content=str(i)) for i in range(8)]
    files = {"main.py": "", "config/地图.json": "{}"}
    assert deepseek.project_chat("地图", files, "加建图", history, "运行库说明") == (
        "可预览修改", changes, 42,
    )
    conn.assert_called_once_with("api.deepseek.com", timeout=180)
    body = client.request.call_args.kwargs["body"]
    assert b"dummy-credential" not in body
    data = json.loads(body)
    assert data["response_format"] == {"type": "json_object"}
    assert data["max_tokens"] >= 8192
    system, *turns, request = data["messages"]
    assert system["role"] == "system" and "运行库说明" in system["content"]
    assert "RFLYARM_OUTPUT" in system["content"] and "metrics.json" in system["content"]
    assert turns == history[-6:] and request["role"] == "user"
    assert json.loads(request["content"]) == dict(name="地图", files=files, instruction="加建图")


@pytest.mark.parametrize("text", [
    '{"reply":"x","steps":[]}', '{"reply":"x","files":null}',
    '{"reply":"x","files":{"main.py":"a","main.py":"b"}}',
    '{"reply":"x","files":{},"delete":["main.py"]}',
])
def test_project_chat_rejects_ambiguous_or_non_file_responses(conn, text):
    choice = dict(message=dict(content=text), finish_reason="stop")
    conn.return_value.getresponse.return_value.read.return_value = json.dumps(
        dict(choices=[choice], usage=dict(total_tokens=42))
    ).encode()
    with pytest.raises(deepseek.ModelError, match="项目建议"):
        deepseek.project_chat("node", {"main.py": ""}, "解释", [], "")


@pytest.mark.parametrize("status", [302, 401, 402, 429, 500])
def test_provider_errors_have_no_key_or_raw_body(conn, status):
    response = conn.return_value.getresponse.return_value
    response.status = status
    with pytest.raises(deepseek.ModelError) as error:
        deepseek.ask("test", [], {}, None)
    assert str(status) in str(error.value) and "dummy-credential" not in str(error.value)
    response.read.assert_not_called()


@pytest.mark.parametrize(
    "data",
    [
        b"empty",
        b"{}",
        mock_response(None),
        mock_response({"reply": "ok", "steps": []}, "length"),
        mock_response({"reply": "ok", "steps": [FLY]}),
        mock_response({"reply": "ok", "steps": [MOVE]}),
        mock_response({"reply": "no steps"}),
        mock_response({"reply": "ok", "steps": False}),
    ],
)
def test_malformed_or_offline_plan_does_not_execute(conn, data):
    conn.return_value.getresponse.return_value.read.return_value = data
    with pytest.raises((deepseek.ModelError, ValueError)):
        deepseek.ask("test", [], {"ready": False}, None)


def test_api_unavailable(conn):
    conn.return_value.request.side_effect = TimeoutError("details")
    with pytest.raises(deepseek.ModelError, match="超时"):
        deepseek.ask("test", [], {}, None)
    assert conn.return_value.close.called


def test_reject_ground_hover_and_airborne_wait():
    with pytest.raises(ValueError):
        validate_steps([dict(action="hold", seconds=1)], active=False)
    with pytest.raises(ValueError):
        validate_steps([FLY, dict(action="wait", seconds=1)], active=False)
    assert validate_steps([dict(action="wait", seconds=1)], active=False)
