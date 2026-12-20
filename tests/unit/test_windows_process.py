"""Process lifecycle tests independent of Isaac Sim and ROS."""
import os
from pathlib import Path
import signal
import subprocess
import sys
from unittest import TestCase, mock

from rflyarm.launch import process


class SimulatorProcessTests(TestCase):
    def test_windows_launch_uses_python_in_own_group(self):
        with (
            mock.patch.object(sys, "platform", "win32"),
            mock.patch.object(subprocess, "CREATE_NEW_PROCESS_GROUP", 512, create=True),
            mock.patch.object(subprocess, "Popen") as popen,
        ):
            self.assertIs(process.start_simulator(), popen.return_value)
            popen.assert_called_once_with(
                [sys.executable, str(process.SIMULATION_LAUNCHER)],
                cwd=process.PROJECT_ROOT,
                creationflags=512,
            )

    def test_windows_graceful_stop(self):
        child = mock.Mock(pid=42)
        child.poll.return_value = None
        with (
            mock.patch.object(sys, "platform", "win32"),
            mock.patch.object(signal, "CTRL_BREAK_EVENT", 1, create=True),
            mock.patch.object(subprocess, "run") as kill_tree,
        ):
            process.stop_simulator(child)
            child.send_signal.assert_called_once_with(1)
            child.wait.assert_called_once_with(timeout=10.0)
            kill_tree.assert_not_called()

    def test_windows_without_a_console_stops_only_the_launched_tree(self):
        child = mock.Mock(pid=42)
        child.poll.side_effect = [None, None, 0]
        child.send_signal.side_effect = OSError("no shared console")
        with (
            mock.patch.object(sys, "platform", "win32"),
            mock.patch.object(signal, "CTRL_BREAK_EVENT", 1, create=True),
            mock.patch.dict(os.environ, {"SystemRoot": "Windows"}),
            mock.patch.object(subprocess, "run") as kill_tree,
        ):
            process.stop_simulator(child)
            (args,) = kill_tree.call_args.args
            self.assertEqual(Path(args[0]).name, "taskkill.exe")
            self.assertEqual(args[1:], ["/PID", "42", "/T", "/F"])
            child.wait.assert_called_once_with()
            child.kill.assert_not_called()

    def test_posix_launch_and_stop_keep_existing_session_behavior(self):
        with (
            mock.patch.object(sys, "platform", "linux"),
            mock.patch.object(os, "access", return_value=True),
            mock.patch.object(subprocess, "Popen") as popen,
            mock.patch.object(os, "killpg", create=True) as killpg,
        ):
            child = process.start_simulator()
            popen.assert_called_once_with(
                [sys.executable, str(process.SIMULATION_LAUNCHER)], cwd=process.PROJECT_ROOT, start_new_session=True
            )
            child.poll.return_value = None
            process.stop_simulator(child)
            killpg.assert_called_once_with(child.pid, signal.SIGTERM)
