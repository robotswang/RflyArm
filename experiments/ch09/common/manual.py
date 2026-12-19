"""Discrete operator commands; read only from the foreground Windows console."""


def keyboard(action, rows, pause):
    from msvcrt import getwch

    keys = {"align": ("a", "对准"), "approach": ("w", "靠近并预转腕"),
            "close": ("c", "夹持"), "loosen": ("l", "旋松"), "tighten": ("t", "回拧")}
    key, label = keys[action]
    while True:
        r = rows[-1]
        print(f"{r['demo']} | t={r['t_s']:.1f} s | 偏差 {r['x_mm']:.1f} mm | "
              f"接触力 {r['force_n']:.1f} N | 旋合角 {r['progress_deg']:.1f}°")
        print(f"按 {key.upper()} {label}，空格保持 0.3 s，Esc 取消。", flush=True)
        k = getwch().lower()
        if k in ("\x00", "\xe0"):
            getwch()
        elif k == "\x1b":
            raise SystemExit("已取消示范，本批不写入文件。")
        elif k == " ":
            pause()
        elif k == key:
            return
