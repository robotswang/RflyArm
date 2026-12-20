"""Simulator session management independent of ROS client imports."""

import os
import signal
import subprocess
import sys

from rflyarm.core.assets import REPO_ROOT as PROJECT_ROOT

SIMULATION_LAUNCHER = PROJECT_ROOT / "simulation" / "run_simulation.py"


def start_group(argv, **options):
    """Start only the processes owned by this caller in a new process group."""
    if sys.platform == "win32":
        return subprocess.Popen(argv, creationflags=subprocess.CREATE_NEW_PROCESS_GROUP, **options)
    return subprocess.Popen(argv, start_new_session=True, **options)


def start_simulator() -> subprocess.Popen:
    """Launch via Python so unpacked sources need no POSIX execute bit."""
    if not SIMULATION_LAUNCHER.is_file():
        raise FileNotFoundError(f"Simulation launcher not found: {SIMULATION_LAUNCHER}")
    return start_group([sys.executable, str(SIMULATION_LAUNCHER)], cwd=PROJECT_ROOT)


def _stop_windows(simulator: subprocess.Popen) -> None:
    """Stop the simulator's process group, including the Isaac Python child."""
    try:
        simulator.send_signal(signal.CTRL_BREAK_EVENT)
        simulator.wait(timeout=10.0)
        return
    except (OSError, subprocess.TimeoutExpired):
        # SSH sessions may have no shared console for CTRL_BREAK_EVENT.
        if simulator.poll() is not None:
            return

    # Killing only the launcher can orphan Kit or the virtualenv interpreter.
    taskkill = os.path.join(os.environ["SystemRoot"], "System32", "taskkill.exe")
    try:
        subprocess.run(
            [taskkill, "/PID", str(simulator.pid), "/T", "/F"],
            timeout=10.0,
            stdout=subprocess.DEVNULL,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        pass
    if simulator.poll() is None:
        simulator.kill()
    simulator.wait()


def stop_simulator(simulator: subprocess.Popen | None) -> None:
    if simulator is None or simulator.poll() is not None:
        return
    if sys.platform == "win32":
        _stop_windows(simulator)
        return
    try:
        os.killpg(simulator.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        simulator.wait(timeout=10.0)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(simulator.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        simulator.wait()
