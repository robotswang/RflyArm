"""Validate project sources without loading ROS, Isaac Sim, NumPy or OpenCV."""

import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "rflyarm" / "agent" / "templates"


def test_projects_have_standalone_python_310_entrypoints():
    for name in ("ros2", "vision", "mapping", "navigation"):
        project = ROOT / name
        assert (project / "README.md").read_text(encoding="utf-8").strip()
        assert (project / "main.py").is_file()
        for path in project.rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"), str(path), feature_version=10)
            compile(tree, str(path), "exec")
            # The runner exposes only the copied project and ROS/system dependencies.
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    modules = [node.module or ""]
                elif isinstance(node, ast.Import):
                    modules = [alias.name for alias in node.names]
                else:
                    continue
                for module in modules:
                    assert module.split(".")[0] not in {"rflyarm", "simulation"}
                    if module.startswith("src."):
                        assert project.joinpath(*module.split(".")).with_suffix(".py").is_file()


def test_navigation_uses_latest_goal_and_queued_task_actions():
    from simulation.ros.contract import DEFAULT_PUBLISH_CONFIG, TOPICS

    tree = ast.parse((ROOT / "navigation/main.py").read_text(encoding="utf-8"))
    depths = {
        ast.literal_eval(call.args[1]): ast.literal_eval(call.args[2])
        for call in ast.walk(tree)
        if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
        and call.func.attr == "create_publisher"
    }
    assert depths == {
        TOPICS.task_command: DEFAULT_PUBLISH_CONFIG.task_command_queue_depth,
        TOPICS.drone_command_pose: DEFAULT_PUBLISH_CONFIG.command_queue_depth,
    }


def test_default_detector_config():
    config = json.loads((ROOT / "vision/config/detector.json").read_text(encoding="utf-8"))
    assert config["topic"] == "/hand_camera/color/image_raw"
    assert 0 <= config["canny_low"] < config["canny_high"]
    assert config["min_area_px"] > 0
    assert config["max_boxes"] > 0
