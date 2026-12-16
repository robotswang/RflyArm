"""The key stays in the server. Only the fixed DeepSeek HTTPS endpoint is contacted."""

from http.client import HTTPSConnection, HTTPException
import json
import os
from pathlib import Path
import stat

from rflyarm.agent.plan import LIMITS, MAX_STEPS, validate_steps
from rflyarm.core.assets import REPO_ROOT

MODEL = "deepseek-flash"

SYSTEM = (
    """你是 RflyArm 本地 Isaac Sim 仿真实验助手。使用中文简洁回答，纯文本。仅返回一个 JSON 对象：
{"reply":"给用户的回答或计划摘要","steps":[]}。
每条用户消息都附带最新仿真状态和最近一次实测结果，历史方案未必执行，以最新状态为准。
只有用户明确要求执行可支持的仿真实验时才提供 steps，执行前由用户在界面单独确认。绝不声称已经执行计划。
仅咨询、分析、任务不清、状态未就绪、超出边界或有任何不支持的要求时，解释原因，steps 为空，禁止擅自修改目标或只执行部分任务。
你看不到画面、文件、终端、密钥和真实硬件。不要编造数据。要求急停时请用户立即点击界面停止仿真按钮。
每步为扁平对象，action 和其参数放在同一级。允许动作和参数范围见末尾。
takeoff 无参数，只有未起飞时才可用，从地面起飞到 (0,0,1) m。active=true 时切勿重复起飞。
move_to 必须在起飞后，x,y,z 均为 map 绝对坐标，单位米。高度变化时保持其余坐标不变。相对指令根据起点换算。
地面锁定仅限制平台位移，并不限制起飞和夹爪开合。请根据每一步执行后的平台状态选择动作：
未起飞时允许 takeoff、gripper、wait。起飞后允许 move_to、gripper、hold。
gripper 在地面锁定或空中均可直接执行。value 为归一化开度，-1 为 0% 闭合，1 为 100% 张开。回复使用百分比开度。
wait 和 hold 的时长为 seconds 仿真秒。wait 表示地面等待，hold 表示空中悬停。要求悬停且未起飞时应先起飞。
示例：地面锁定时，用户要求闭合夹爪，保持 1 秒后重新张开：
{"reply":"将闭合夹爪，等待 1 秒，再重新张开。请核对计划。","steps":[{"action":"gripper","value":-1},{"action":"wait","seconds":1},{"action":"gripper","value":1}]}。
示例：未起飞时用户要求起飞到 1.5 米并悬停 3 秒，可用
{"reply":"将起飞至 1.5 米并保持 3 秒，请核对计划。","steps":[{"action":"takeoff"},{"action":"move_to","x":0,"y":0,"z":1.5},{"action":"hold","seconds":3}]}。
"""
    + f"最多 {MAX_STEPS} 步，参数范围（含端点）{json.dumps(LIMITS)}"
)


class ModelError(RuntimeError):
    """Only display controlled messages. Never return provider bodies or headers."""


def read_key(path: Path = REPO_ROOT / ".env") -> str:
    key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not key and path.is_file():
        if path.is_symlink() or stat.S_IMODE(path.stat().st_mode) & 0o077:
            raise ModelError("请使用当前用户的普通文件保存密钥，并执行 chmod 600 .env")
        for line in path.read_text(encoding="utf-8").splitlines():
            name, _, value = line.partition("=")
            if name.strip() == "DEEPSEEK_API_KEY":
                key = value.strip().strip("\"'")
                break
    if not key or not key.isascii() or not key.isprintable() or " " in key:
        raise ModelError("请在仓库根目录 .env 中配置有效的 DEEPSEEK_API_KEY")
    return key


def complete(messages, key):
    payload = json.dumps(
        dict(
            model=MODEL,
            messages=messages,
            thinking={"type": "disabled"},
            response_format={"type": "json_object"},
            max_tokens=1024,
            temperature=0.1,
            stream=False,
        ),
        ensure_ascii=False,
    ).encode()
    conn = HTTPSConnection("api.deepseek.com", timeout=35)
    try:
        conn.request(
            "POST",
            "/chat/completions",
            body=payload,
            headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
        )
        res = conn.getresponse()
        if res.status != 200:
            reason = {401: "密钥无效", 402: "账户余额不足", 429: "请求过于频繁"}.get(
                res.status, "接口暂不可用"
            )
            raise ModelError(f"DeepSeek {reason}（HTTP {res.status}）")
        body = res.read(128 * 1024)
    except (HTTPException, OSError):
        raise ModelError("无法连接 DeepSeek 或请求超时，请检查网络后重试") from None
    finally:
        conn.close()
    try:
        data = json.loads(body)
        choice = data["choices"][0]
        if choice["finish_reason"] != "stop":
            raise ValueError()
        content = json.loads(choice["message"]["content"])
        reply = content["reply"]
        if not isinstance(reply, str) or not reply.strip() or set(content) != {"reply", "steps"}:
            raise ValueError()
        return reply.strip(), content["steps"], int(data["usage"]["total_tokens"])
    except (KeyError, IndexError, TypeError, ValueError, RecursionError):
        raise ModelError("模型响应不完整，未生成可执行计划，请重新描述任务") from None


def ask(text, history, state, result, api_key=None):
    context = {"request": text, "state": state, "last_result": result}
    messages = [
        {"role": "system", "content": SYSTEM},
        *history[-8:],
        {"role": "user", "content": json.dumps(context, ensure_ascii=False, allow_nan=False)},
    ]
    reply, steps, tokens = complete(messages, api_key or read_key())
    if steps != []:
        steps = validate_steps(steps, active=state.get("active", False))
        if not state.get("ready"):
            raise ModelError("仿真尚未就绪，本次没有生成操作计划")
    return reply, steps, tokens
