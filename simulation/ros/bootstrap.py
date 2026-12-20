"""Runtime bootstrap helpers for Isaac Sim's bundled ROS 2 Python packages."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import sys


_dll_directories = {}


def ensure_isaac_ros_python_path() -> None:
    """Expose the matching Isaac Sim ROS Python packages in ``sys.path``.

    Isaac Lab's launcher sets ``ISAACLAB_PATH``.  Prefer the explicit
    ``ISAACSIM_PATH`` when available, then use the launcher's stable
    ``ISAACLAB_PATH/_isaac_sim`` location.  This avoids guessing an install
    root from ``sys.executable.parents`` while supporting a clean shell where
    ``ISAACSIM_PATH`` is unset.
    """

    ros_distro = os.environ.get("ROS_DISTRO", "humble").strip() or "humble"
    roots: list[Path] = []
    for value in (
        os.environ.get("ISAACSIM_PATH"),
        (
            str(Path(os.environ["ISAACLAB_PATH"]) / "_isaac_sim")
            if os.environ.get("ISAACLAB_PATH")
            else None
        ),
    ):
        if not value:
            continue
        candidate = Path(value).expanduser().resolve()
        if candidate not in roots:
            roots.append(candidate)

    for root in roots:
        ros_python_path = root / "exts" / "isaacsim.ros2.core" / ros_distro / "rclpy"
        if ros_python_path.is_dir():
            path = str(ros_python_path)
            if path in sys.path:
                sys.path.remove(path)
            if sys.platform == "win32":
                # Retain the directory handle for lazily loaded ROS type support.
                lib = ros_python_path.parent / "lib"
                if lib not in _dll_directories:
                    _dll_directories[lib] = os.add_dll_directory(str(lib))
                # The bundled ROS tree also contains a copy of NumPy. Prefer
                # the venv's NumPy and its matching DLLs on Windows.
                sys.path.append(path)
            else:
                sys.path.insert(0, path)
            return

    # Permit importing from a correctly configured external ROS process, but
    # provide a useful error when neither environment is usable.
    try:
        if importlib.util.find_spec("rclpy") is not None:
            return
    except (ImportError, ModuleNotFoundError, ValueError):
        pass
    searched = ", ".join(str(root) for root in roots) or "<none>"
    raise FileNotFoundError(
        "Isaac Sim ROS 2 Python backend not found; searched "
        f"{searched} for distro '{ros_distro}'"
    )


__all__ = ["ensure_isaac_ros_python_path"]
