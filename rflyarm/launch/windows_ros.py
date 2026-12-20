"""Compatibility entry point for the original Windows tools."""

from rflyarm.launch.ros_tools import main

if __name__ == "__main__":
    raise SystemExit(main())
