"""Self-contained Chapter 7 reports, generated from the same trials as the CSVs."""

from base64 import b64encode
from datetime import datetime
from html import escape
import json
from pathlib import Path
from statistics import fmean


def _text(value):
    return escape(str(value))


def _table(headers, rows):
    head = "".join(f'<th scope="col">{_text(label)}</th>' for label in headers)
    body = []
    for first, *values in rows:
        cells = "".join(f"<td>{_text(value)}</td>" for value in values)
        body.append(f'<tr><th scope="row">{_text(first)}</th>{cells}</tr>')
    return (f'<div class="scroll" tabindex="0"><table><thead><tr>{head}</tr></thead>'
            f'<tbody>{"".join(body)}</tbody></table></div>')


def _figure(path, caption):
    data = b64encode(path.read_bytes()).decode("ascii")
    return (f'<figure><figcaption>{_text(caption)}</figcaption>'
            f'<img alt="{_text(caption)}" src="data:image/png;base64,{data}"></figure>')


def _write(out, cfg, number, title, description, metrics, analysis, table, note, charts):
    style = Path(__file__).with_name("report.css").read_text(encoding="utf-8")
    config = json.dumps(cfg, ensure_ascii=False, indent=2)
    items = "".join(f"<div><dt>{_text(k)}</dt><dd>{_text(v)}</dd></div>" for k, v in metrics)
    figures = "".join(_figure(out / name, label) for name, label in charts)
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    html = f"""<!doctype html>
<html lang="zh-CN"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>实验 {number} · {_text(title)} | RflyArm</title>
<style>{style}</style>
</head><body><main>
<header><div class="mast"><strong>RflyArm</strong><span>第 7 章　空中具身智能仿真平台</span></div>
<h1><span>{number}</span>{_text(title)}</h1><p>{_text(description)}</p></header>
<dl>{items}</dl>
<section><h2>结果分析</h2><p>{_text(analysis)}</p>{table}<p class="note">{_text(note)}</p></section>
<section><h2>可视化结果</h2>{figures}</section>
<details><summary>查看本次实验配置</summary><pre>{_text(config)}</pre></details>
<footer>数字仿真教学 · 结果仅描述本批数据，不能用于批准实机飞行。<span>生成时间 {now}</span></footer>
</main></body></html>
"""
    report = out / "report.html"
    report.write_text(html, encoding="utf-8")
    print(f"Report saved to {report}")


def _success(rows):
    count = sum(r["success"] for r in rows)
    return f"{count}/{len(rows)}  ({count / len(rows):.1%})"


def control_report(out, cfg, trials):
    labels = {"baseline": "基准", "wind": "风速变化", "lamp": "灯位变化", "thrust_limit": "推力受限"}
    metrics = [("试验次数", len(trials)), ("每组种子数", cfg["trials"]),
               ("目标高度", f'{cfg["alignment_height_m"]:g} m'), ("控制接口", cfg["actuation"])]
    rows = []
    differences = []
    for condition in cfg["conditions"]:
        paired = [r for r in trials if r["condition"] == condition]
        pd, pid = ([r for r in paired if r["controller"] == name] for name in ("PD", "PID"))
        delta = fmean(r["success"] for r in pid) - fmean(r["success"] for r in pd)
        differences.append(delta)
        rows.append((labels.get(condition, condition), _success(pd), _success(pid), f"{delta * 100:+.1f}",
                     f'{100 * fmean(r["rmse_m"] for r in pd):.2f}',
                     f'{100 * fmean(r["rmse_m"] for r in pid):.2f}'))
    table = _table(["工况", "PD 成功", "PID 成功", "差值（百分点）", "PD 误差 (cm)", "PID 误差 (cm)"], rows)
    criteria = (f'在 {cfg["duration_s"]:g} s 内完成对准。末段连续 {cfg["hold_s"]:g} s 保持位置误差'
                f' ≤ {100 * cfg["position_tolerance_m"]:g} cm、倾角 ≤ {cfg["tilt_tolerance_deg"]:g}°、'
                f'速度 ≤ {cfg["speed_tolerance_mps"]:g} m/s。')
    if any(differences):
        comparison = (f'按相同种子配对后，PID 在 {sum(d > 0 for d in differences)} 种工况下的成功率高于 PD，'
                      f'{differences.count(0)} 种持平，{sum(d < 0 for d in differences)} 种低于 PD。')
    else:
        comparison = "本批各工况下 PD 与 PID 的成功率均相同，可进一步比较位置误差和姿态响应。"
    summary = (f'{comparison}本批有 {sum(r["unsafe"] for r in trials)} 次触发保护，'
               f'{sum(r["deadline_missed"] for r in trials)} 次超时。')
    note = "差值为 PID 成功率减去 PD 成功率。误差为各次位置均方根误差的平均值。提前终止时只统计已记录的轨迹。"
    _write(out, cfg, "7.1", "统一初始条件下的控制变量对比", criteria, metrics, summary, table, note,
           [("success_rate.png", "不同工况下的配对成功率"),
            ("tracking_error.png", "位置误差随仿真时间的变化"),
            ("attitude_response.png", "基准工况下的横滚角与俯仰角")])


def mode_report(out, cfg, trials):
    anchor, hover = ([r for r in trials if r["group"] == group] for group in ("anchor", "hover"))
    metrics = [("配对数", len(anchor)), ("Y 向风速", f'{cfg.get("wind_y_mps", 0):g} m/s'),
               ("锚定成功", _success(anchor)), ("悬停成功", _success(hover))]

    def compare(key, aggregate=fmean):
        return tuple(aggregate(r[key] for r in group) for group in (anchor, hover))

    drift_a, drift_h = compare("peak_drift_mm")
    rows = []
    for label, (a, h) in [
        ("平均松动角 (°)", compare("rotation_deg")),
        ("平均峰值漂移 (mm)", (drift_a, drift_h)),
        ("平均峰值倾角 (°)", compare("peak_tilt_deg")),
        ("最大采样接触力 (N)", compare("peak_contact_n", max)),
    ]:
        rows.append((label, f"{a:.3f}", f"{h:.3f}", f"{h - a:+.3f}"))
    table = _table(["指标", "锚定", "悬停", "悬停 − 锚定"], rows)
    description = (f'两种模式共用相同的灯位扰动和动作序列。旋拧阶段松动角严格大于 {cfg["success_deg"]:g}° '
                   '记为成功，夹紧阶段的转角单独记录。')
    delta = 100 * (fmean(r["success"] for r in hover) - fmean(r["success"] for r in anchor))
    comparison = "两种模式的成功率相同。" if delta == 0 else f"悬停与锚定的成功率之差为 {delta:+.1f} 个百分点。"
    summary = (f'{comparison}锚定组的平均峰值漂移为 {drift_a:.3f} mm，悬停组为 {drift_h:.3f} mm。'
               f'本批 {len(trials)} 次试验中，采样接触力超过 {cfg["force_limit_n"]:g} N 的有 '
               f'{sum(r["unsafe"] for r in trials)} 次，超过 {cfg["deadline_s"]:g} s 时限的有 '
               f'{sum(r["deadline_missed"] for r in trials)} 次。')
    note = "漂移和倾角先取每次试验的峰值，再对同一模式求平均。接触力仅取记录到的最大值，采样间可能出现更高的瞬时冲击。"
    _write(out, cfg, "7.2", "锚定与悬停模式的策略对比", description, metrics, summary, table, note,
           [("comparison.png", "末端轨迹、接触力与基座漂移对比")])


def gate_report(out, cfg, decisions, case):
    gates = cfg["gates"]
    passed = sum(r["passed"] for r in decisions)
    metrics = [("仿真记录", sum(r["n"] for r in decisions)), ("试验组数", len(decisions)),
               ("置信水平", f'{cfg["confidence"]:.1%}'),
               ("通过组数", f"{passed}/{len(decisions)}" if decisions else "未判定")]
    description = (f'各组分别计算双侧 Clopper–Pearson 区间。成功率下界 ≥ {gates["min_success_lower"]:.1%}、'
                   f'不安全率 ≤ {gates["max_unsafe_rate"]:.1%}、接触力峰值 ≤ {gates["max_contact_n"]:g} N、'
                   f'超时率 ≤ {gates["max_deadline_miss_rate"]:.1%} 时，该组通过。')
    checks = {"success_ok": "成功率下界", "safety_ok": "不安全率", "force_ok": "接触力", "timing_ok": "超时率"}
    rows = []
    for r in decisions:
        failed = [label for key, label in checks.items() if not r[key]]
        rows.append((f'{r["experiment"]} / {r["group"]}', f'{r["k"]}/{r["n"]}',
                     f'{r["lower"]:.2%} – {r["upper"]:.2%}', f'{r["unsafe_rate"]:.2%}',
                     f'{r["peak_contact_n"]:.2f}', f'{r["deadline_miss_rate"]:.2%}',
                     "通过" if r["passed"] else "未通过 · " + "、".join(failed)))
    headers = ["实验 / 分组", "成功", "置信区间", "不安全率", "峰值 (N)", "超时率", "判定及未达标项"]
    table = _table(headers, rows) if rows else ""
    if decisions:
        misses = sum(not r["success_ok"] for r in decisions)
        summary = f"本批 {len(decisions)} 组中有 {passed} 组通过全部门限，{misses} 组的成功率下界未达标。"
        example = next((r for r in decisions if r["k"] == r["n"] and not r["success_ok"]), None)
        if example:
            summary += (f'例如，{example["experiment"]} / {example["group"]} 的 {example["n"]} 次试验全部成功，'
                        f'但置信下界仅为 {example["lower"]:.2%}。')
        summary += "各组独立判定，表中数值经四舍五入。"
    else:
        summary = "未读取到仿真记录，暂不作准入判定。下图仅展示教学示例。"
    note = (f'独立教学反例使用固定门限。{case["n"]} 次试验中成功 {case["k"]} 次，综合得分 {case["score"]:.1f}，'
            f'但不安全率 {case["unsafe_rate"]:.0%} 超过 {case["max_unsafe_rate"]:.0%} 的上限，仍未通过。'
            '此例不计入仿真统计。')
    _write(out, cfg, "7.3", "成功率置信区间与合取准入门", description, metrics, summary, table, note,
           [("intervals.png", "样本量与置信区间宽度" + ("，以及各仿真组的判定" if decisions else "（教学示例）"))])
