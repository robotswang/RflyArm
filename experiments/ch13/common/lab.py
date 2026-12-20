"""Shared chapter helpers, with this chapter's title and report stylesheet."""
from functools import partial
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from rflyarm.experiment import load_config, pyplot, report as render, save_csv
from rflyarm.launch.bootstrap import bootstrap_offline as bootstrap

report = partial(render, chapter="第 13 章　基于预训练大模型的具身操作", style_path=Path(__file__).with_name("report.css"))


def __getattr__(name):
    if name == "plt":
        return pyplot()
    raise AttributeError(name)
