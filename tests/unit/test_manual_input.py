"""Chapter 9 keyboard checks without ROS, a simulator or a desktop."""

import sys
import unittest
from unittest.mock import Mock, patch

from experiments.ch09.common import manual


class ManualInputTests(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(demo="H01", t_s=0., x_mm=0., force_n=0., progress_deg=0.)]
        self.pause = Mock()
        self.stdin = Mock()
        self.stdin.isatty.return_value = True
        self.stdin.fileno.return_value = 7
        for context in (patch.object(sys, "stdin", self.stdin), patch("builtins.print")):
            context.start()
            self.addCleanup(context.stop)

    def test_requires_terminal(self):
        self.stdin.isatty.return_value = False
        with self.assertRaisesRegex(SystemExit, "交互式终端"):
            manual.keyboard("align", self.rows, self.pause)

    def test_windows_scan_code_pause_and_command(self):
        console = Mock()
        console.getwch.side_effect = ["\xe0", "A", "w", " ", "A"]
        with patch.object(sys, "platform", "win32"), patch.dict(sys.modules, msvcrt=console):
            manual.keyboard("align", self.rows, self.pause)
        self.pause.assert_called_once_with()
        self.assertEqual(console.getwch.call_count, 5)

    def test_linux_restores_terminal_on_return_cancel_and_interrupt(self):
        for key, error in [(b"C", None), (b"\x1b", SystemExit), (b"", SystemExit),
                           (KeyboardInterrupt(), KeyboardInterrupt)]:
            tty, termios, select = Mock(), Mock(), Mock()
            select.select.return_value = ([], [], [])
            with self.subTest(key=key), patch.object(sys, "platform", "linux"), \
                    patch.dict(sys.modules, tty=tty, termios=termios, select=select), \
                    patch.object(manual.os, "read", side_effect=[key]):
                if error:
                    with self.assertRaises(error):
                        manual.keyboard("close", self.rows, self.pause)
                else:
                    manual.keyboard("close", self.rows, self.pause)
                tty.setcbreak.assert_called_once_with(7)
                termios.tcsetattr.assert_called_once_with(
                    7, termios.TCSAFLUSH, termios.tcgetattr.return_value
                )

    def test_linux_cursor_key_does_not_cancel(self):
        select = Mock()
        select.select.return_value = ([7], [], [])
        with patch.object(sys, "platform", "linux"), \
                patch.dict(sys.modules, tty=Mock(), termios=Mock(), select=select), \
                patch.object(manual.os, "read", side_effect=[b"\x1b", b"[", b"l"]):
            manual.keyboard("loosen", self.rows, self.pause)
        self.pause.assert_not_called()
