"""Local helpers for 第 15 章　具身智能系统的持续学习与递归自改进. No simulator or ROS import is required here."""
import csv
from html import escape
import json
import os
from pathlib import Path
import subprocess
import sys
import webbrowser


def bootstrap(script):
    """Select the same isolated Windows Python as the simulator."""
    root = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(root))
    from rflyarm.launch.bootstrap import isaac_environment, isaac_paths
    python, _ = isaac_paths()
    if python.is_file() and Path(sys.executable).resolve() != python.resolve():
        env = isaac_environment(ros=False)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        raise SystemExit(subprocess.call([str(python), str(Path(script).resolve()), *sys.argv[1:]], env=env))


def load_config(folder):
    import yaml
    return yaml.safe_load((Path(folder) / "config.yaml").read_text(encoding="utf-8"))


def save_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    records = iter(rows)
    first = next(records)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(first))
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(records)


def __getattr__(name):
    if name != "plt":
        raise AttributeError(name)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": ["Microsoft YaHei", "DejaVu Sans"],
                         "axes.unicode_minus": False, "axes.titleweight": "bold",
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.axisbelow": True, "legend.frameon": False, "figure.dpi": 120,
                         "axes.edgecolor": "#afc1cc", "text.color": "#18364b",
                         "axes.labelcolor": "#18364b", "grid.color": "#dfe8ec"})
    return plt


def report(out, *, title, config, metrics, analysis, figures, headless=False, note="", headers=(), rows=()):
    from base64 import b64encode
    from datetime import datetime
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    def text(x):
        return escape(str(x))
    def image(name, label):
        data = b64encode((out / name).read_bytes()).decode("ascii")
        return (f'<figure><figcaption>{text(label)}</figcaption>'
                f'<img alt="{text(label)}" src="data:image/png;base64,{data}"></figure>')
    config_text = json.dumps(config, ensure_ascii=False, indent=2, default=str, allow_nan=False)
    (out / "config.json").write_text(config_text + "\n", encoding="utf-8")
    style = Path(__file__).with_name("report.css").read_text(encoding="utf-8")
    items = "".join(f"<div><dt>{text(k)}</dt><dd>{text(v)}</dd></div>" for k, v in metrics.items())
    table = ""
    if headers:
        head = "".join(f'<th scope="col">{text(k)}</th>' for k in headers)
        body = []
        for key, *values in rows:
            cells = "".join(f"<td>{text(x)}</td>" for x in values)
            body.append(f'<tr><th scope="row">{text(key)}</th>{cells}</tr>')
        table = (f'<div class="scroll" tabindex="0"><table><thead><tr>{head}</tr></thead>'
                 f'<tbody>{"".join(body)}</tbody></table></div>')
    charts = "".join(image(*pair) for pair in figures)
    html = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{text(title)} | RflyArm</title><style>{style}</style></head><body><main>
<header><div class="mast"><strong>RflyArm</strong><span>第 15 章　具身智能系统的持续学习与递归自改进</span></div>
<h1>{text(title)}</h1><p class="note">{text(note)}</p></header><dl>{items}</dl>
<section><h2>结果分析</h2><p>{text(analysis)}</p>{table}</section>
<section><h2>可视化结果</h2>{charts}</section>
<details><summary>查看本次实验配置</summary><pre>{text(config_text)}</pre></details>
<footer>教学实验 · 所有指标仅描述本批记录。<span>生成时间 {datetime.now():%Y-%m-%d %H:%M}</span></footer>
</main></body></html>"""
    path = out / "report.html"
    path.write_text(html, encoding="utf-8")
    print(f"Report saved to {path}")
    if not headless:
        webbrowser.open(path.resolve().as_uri())
