"""Read one operator command at a time from an interactive terminal."""

import os
import sys


def _read_key():
    if sys.platform == "win32":
        from msvcrt import getwch

        key = getwch()
        if key in ("\x00", "\xe0"):
            getwch()  # Consume the scan code of a function or cursor key.
            return None
        return key

    import select
    import termios
    import tty

    fd = sys.stdin.fileno()
    saved = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)  # Disable echo and line buffering, keep Ctrl+C.
        key = os.read(fd, 1)
        # Arrow and function keys start with Esc. Discard the rest on restore.
        if key == b"\x1b" and select.select([fd], [], [], 0.05)[0]:
            if os.read(fd, 1) in (b"[", b"O"):
                return None
        return key.decode("ascii", errors="replace")
    finally:
        termios.tcsetattr(fd, termios.TCSAFLUSH, saved)


def require_terminal():
    if sys.stdin is None or not sys.stdin.isatty():
        raise SystemExit("--record 需要交互式终端，请在前台运行并取消标准输入重定向。")


def keyboard(action, rows, pause):
    require_terminal()
    keys = {"align": ("a", "对准"), "approach": ("w", "靠近并预转腕"),
            "close": ("c", "夹持"), "loosen": ("l", "旋松"), "tighten": ("t", "回拧")}
    key, label = keys[action]
    while True:
        r = rows[-1]
        print(f"{r['demo']} | t={r['t_s']:.1f} s | 偏差 {r['x_mm']:.1f} mm | "
              f"接触力 {r['force_n']:.1f} N | 旋合角 {r['progress_deg']:.1f}°")
        print(f"按 {key.upper()} {label}，空格保持 0.3 s，Esc 取消。", flush=True)
        k = _read_key()
        if k is None:
            continue
        if k in ("", "\x04", "\x1b"):
            raise SystemExit("已取消示范，本批不写入文件。")
        if k == "\x03":
            raise KeyboardInterrupt
        if k == " ":
            pause()
        elif k.lower() == key:
            return
