"""Small, closed command language shared by the planner and ROS worker."""

import math

MAX_STEPS = 12
LIMITS = {
    "takeoff": {},
    "move_to": {"x": (-1, 1), "y": (-1, 1), "z": (0.8, 2.5)},
    "wait": {"seconds": (0.1, 30)},
    "hold": {"seconds": (0.1, 30)},
    "gripper": {"value": (-1, 1)},
}


def validate_steps(steps, *, active: bool) -> list[dict]:
    if not isinstance(steps, list) or not 1 <= len(steps) <= MAX_STEPS:
        raise ValueError(f"计划必须包含 1 至 {MAX_STEPS} 个步骤")
    result = []
    for index, step in enumerate(steps, 1):
        action = step.get("action") if isinstance(step, dict) else None
        if not isinstance(action, str) or action not in LIMITS:
            raise ValueError(f"第 {index} 步不属于支持的仿真动作")
        bounds = LIMITS[action]
        if step.keys() != {"action", *bounds}:
            raise ValueError(f"第 {index} 步参数缺失或包含额外字段")
        if action == "takeoff" and active:
            raise ValueError("平台已经起飞，不能重复起飞")
        if action in ("move_to", "hold") and not active:
            raise ValueError("请先起飞再飞行或悬停，地面保持应使用等待动作")
        if action == "wait" and active:
            raise ValueError("空中等待应使用悬停动作")
        active = active or action == "takeoff"
        validated = {"action": action}
        for name, (low, high) in bounds.items():
            value = step[name]
            if (
                type(value) not in (int, float)
                or not low <= value <= high
                or not math.isfinite(value)
            ):
                raise ValueError(f"第 {index} 步的 {name} 应在 {low} 至 {high} 之间")
            validated[name] = float(value)
        result.append(validated)
    return result
