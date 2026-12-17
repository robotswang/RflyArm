"""The console and ROS run under system Python. Kit uses its own interpreter."""

import argparse
import os
from pathlib import Path
import signal
import sys
import webbrowser

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from rflyarm.launch.bootstrap import bootstrap_ros


def main():
    cli = argparse.ArgumentParser(
        prog="python run.py agent", description="本地 DeepSeek Flash 仿真实验控制台"
    )
    cli.add_argument("--port", type=int, default=8765, help="仅监听 127.0.0.1，0 表示自动选端口")
    cli.add_argument("--domain", type=int, default=169, help="专用本机 ROS 2 域，默认 169")
    cli.add_argument("--no-browser", action="store_true", help="仅打印带会话令牌的本地地址")
    cli.add_argument("--no-sim", action="store_true", help="等待在控制台内启动仿真")
    args = cli.parse_args()
    if not (1 <= args.domain <= 101 or 166 <= args.domain <= 232) or not 0 <= args.port <= 65535:
        cli.error("请使用可用域 1–101 或 166–232，端口 0–65535")
    bootstrap_ros(__file__, "RFLYARM_AGENT_ROS", sys.argv[1:])
    os.environ.update(
        ROS_LOCALHOST_ONLY="1",
        ROS_DOMAIN_ID=str(args.domain),
        RMW_IMPLEMENTATION="rmw_fastrtps_cpp",
    )
    from rflyarm.agent.server import ConsoleServer

    def terminate(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, terminate)
    try:
        # Don't pass the optional environment override to the browser or Kit.
        server = ConsoleServer(args.port, os.environ.pop("DEEPSEEK_API_KEY", "").strip())
    except OSError:
        cli.error("无法绑定本地端口，请尝试 --port 0")
    with server:
        print(
            f"RflyArm · DeepSeek Flash\n{server.url}\n仅限本机，请勿分享链接。按 Ctrl+C 退出。",
            flush=True,
        )
        if not args.no_sim:
            server.session.start()
        if not args.no_browser and (os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY")):
            webbrowser.open(server.url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
