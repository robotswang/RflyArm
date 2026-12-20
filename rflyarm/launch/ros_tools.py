"""Run project tools with the native ROS 2 bindings shipped with Isaac Sim."""

import os
import runpy
import sys

from rflyarm.core.assets import REPO_ROOT
from simulation.ros.bootstrap import ensure_isaac_ros_python_path


def main():
    ensure_isaac_ros_python_path()
    import rclpy
    from rclpy.utilities import get_rmw_implementation_identifier
    from sensor_msgs.msg import JointState
    from rclpy.type_support import check_for_type_support

    check_for_type_support(JointState)
    target = sys.argv.pop(1)
    if target == "check":
        print(os.environ["ROS_DISTRO"], get_rmw_implementation_identifier(), rclpy.__file__)
    elif target == "test":
        # Jazzy ships launch_testing hooks for an older pytest API.
        os.environ.setdefault("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
        import pytest

        return pytest.main(sys.argv[1:])
    elif target == "check-flight":
        runpy.run_path(str(REPO_ROOT / "tools/check_flight.py"), run_name="__main__")
    elif target == "probe":
        runpy.run_path(str(REPO_ROOT / "tools/probe_ros.py"), run_name="__main__")
    else:
        raise SystemExit(f"Unknown ROS tool: {target}")


if __name__ == "__main__":
    raise SystemExit(main())
