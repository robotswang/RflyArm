"""Measure sample quality before event-based alignment of whole trajectories."""
from pathlib import Path
import sys
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common.lab import bootstrap
if __name__ == "__main__":
    bootstrap(__file__)
from common.lab import save_csv, report, plt, load_config


import argparse
import csv
from itertools import groupby

import numpy as np

from common.demo import FIELDS, landmarks, project


def imported(path):
    demos = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = csv.DictReader(f)
        if not {"source", "demo", *FIELDS}.issubset(rows.fieldnames or []):
            raise ValueError("输入须符合实验 9.1 的 raw.csv 列定义")
        for row in rows:
            key = row["demo"]
            if not key.strip() or not row["source"].strip():
                raise ValueError(f"缺少来源或编号，第 {rows.line_num} 行")
            frame = {k: float(row[k]) for k in FIELDS}
            group = demos.setdefault(key, [])
            if (not np.isfinite(list(frame.values())).all() or
                    (group and (frame["t_s"] <= group[-1]["t_s"] or group[0]["source"] != row["source"]))):
                raise ValueError(f"{key} 的时间、来源或读数无效，第 {rows.line_num} 行")
            group.append(dict(source=row["source"], demo=key, **frame))
    return demos


def corrupt(demos, c):
    """Inject deterministic recording faults only in the standalone teaching scenario."""
    for i, records in enumerate(demos.values()):
        start = int(len(records) * (.11, .43, .75)[i % 3])
        for r in records[start:start+c["fault_frames"]]:
            if i % 3 == 0:
                r["u_px"] += 8.
            elif i % 3 == 1:
                r["camera_s"] += .024
            else:
                r["omega_deg_s"] = 1.25 * c["max_spin_deg_s"]


def assess(r, c):
    u, v = project(c, r["x_mm"], r["gap_mm"])
    error = np.hypot(u-r["u_px"], v-r["v_px"])
    skew = abs(r["camera_s"]-r["t_s"])*1000
    reasons = []
    if error > c["max_error_px"]:
        reasons.append("投影")
    if skew > c["max_sync_ms"]:
        reasons.append("同步")
    if (max(abs(r["vx_mm_s"]), abs(r["vz_mm_s"])) > c["max_speed_mm_s"]
            or abs(r["omega_deg_s"]) > c["max_spin_deg_s"] or not 0 <= r["force_n"] <= c["max_force_n"]):
        reasons.append("动作或力")
    return dict(error_px=error, skew_ms=skew, keep=int(not reasons), reason="/".join(reasons))


def align(samples, marks, grid, valid, phase):
    times = np.array([r["t_s"] for r in samples])
    # Phase 0–3 covers start to seating. The final static dwell is excluded.
    if phase:
        q = np.interp(grid, np.arange(4), times[marks[:4]])
    else:
        q = np.linspace(times[marks[0]], times[marks[3]], len(grid))
    left = np.searchsorted(times, q, side="right") - 1
    right = np.searchsorted(times, q, side="left")
    mask = valid[left] & valid[right]
    values = np.column_stack([np.interp(q, times, [r[k] for r in samples])
                              for k in ("x_mm","gap_mm","angle_deg","force_n")])
    values[~mask] = np.nan
    return q, values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="Unmodified raw.csv captured by experiment 9.1")
    parser.add_argument("--headless", action="store_true")
    args = parser.parse_args()
    c = load_config(HERE)
    out = HERE/"outputs"
    raw = HERE.parent/"exp01_demonstrations"/"outputs"/"raw.csv"
    bundled = HERE.parent/"common"/"demonstrations.csv"
    path = args.input or (raw if raw.is_file() else bundled)
    demos = imported(path)
    if not args.input and (len(demos) < 2 or
                           not all(rows[0]["source"] == "isaac_script" for rows in demos.values())):
        path = bundled
        demos = imported(path)
    c["input"] = str(path) if args.input else path.relative_to(HERE.parent).as_posix()
    if not args.input:
        corrupt(demos, c)
    if len(demos) < 2 or c["holdout_every"] < 2 or c["grid_per_phase"] < 2:
        parser.error("需要至少两条轨迹，留出间隔及每阶段网格数不能小于 2")
    c["demos"] = len(demos)
    grid = np.linspace(0, 3, 3*c["grid_per_phase"]+1)
    diagnostics, accepted, stretches, aligned, stats = [], [], [], [], []
    before, after = [], []
    # Split complete demonstrations, before any temporal resampling.
    keys = sorted(demos)
    held = set(keys[c["holdout_every"]-1::c["holdout_every"]] or [keys[-1]])
    for key in keys:
        rows = demos[key]
        split = "holdout" if key in held else "train"
        qc = [dict(**r, split=split, **assess(r, c)) for r in rows]
        diagnostics.extend(qc)
        valid = np.array([bool(r["keep"]) for r in qc])
        for idx, (reason, group) in enumerate(groupby(qc, key=lambda r:r["reason"])):
            span = list(group)
            stretches.append(dict(demo=key, split=split, segment=idx, start_s=span[0]["t_s"],
                                  end_s=span[-1]["t_s"], count=len(span), keep=int(not reason), reason=reason))
            if not reason:
                accepted.extend(dict(**r, segment=idx) for r in span)
        # Never use a rejected observation to locate a phase boundary.
        indices = np.flatnonzero(valid)
        if len(indices) < 5:
            parser.error(f"{key} 合格帧太少，不能对齐")
        marks = indices[landmarks([rows[i] for i in indices], c)]
        times, phases = align(rows, marks, grid, valid, True)
        before.append(align(rows, marks, grid, valid, False)[1])
        after.append(phases)
        for phase, t, values in zip(grid, times, phases):
            ok = np.isfinite(values).all()
            aligned.append(dict(demo=key, split=split, phase=phase, t_s=t, valid=int(ok),
                                **{k: v if ok else "" for k, v in zip(("x_mm","gap_mm","angle_deg","force_n"), values)}))
        stats.append(dict(demo=key, split=split, frames=len(rows), discarded=int((~valid).sum()),
                          contact_x_mm=rows[marks[2]]["x_mm"], contact_s=rows[marks[2]]["t_s"],
                          duration_s=rows[marks[3]]["t_s"]-rows[marks[0]]["t_s"]))
    for name, data in (("samples",diagnostics), ("accepted",accepted), ("segments",stretches),
                       ("aligned",aligned), ("summary",stats)):
        save_csv(out / (name+".csv"), data)

    n = sum(r["discarded"] for r in stats)
    before, after = np.array(before), np.array(after)
    joint = np.isfinite(before).all(axis=(0,2)) & np.isfinite(after).all(axis=(0,2))
    if joint.sum() < 3:
        parser.error("共同有效相位过少，无法比较对齐效果")
    spread = [matrix[:,joint,2].std(axis=0).mean() for matrix in (before, after)]
    fig, ax = plt.subplots(2, 2, figsize=(11.6,7.4), layout="constrained")
    for j,(name, matrix) in enumerate([("按总时长归一化",before),("按事件对齐",after)]):
        x = grid if j else grid*100/3
        for idx,key in enumerate(keys):
            ax[0,j].plot(x, matrix[idx,:,2], lw=1.7, label=key)
        ax[0,j].set_title(f"{name}　平均角度标准差 {spread[j]:.2f}°", loc="left")
        ax[0,j].set_ylabel("回拧角 (°)")
        if j:
            ax[0,j].set_xticks([0,1,2,3], ["起点","对准","接触","旋紧"])
        else:
            ax[0,j].set_xlabel("已用时间占比 (%)")
        ax[0,j].grid(alpha=.65)
    for j, (field, limit, label) in enumerate([
            ("error_px",c["max_error_px"],"重投影残差 (px)"), ("skew_ms",c["max_sync_ms"],"同步误差 (ms)")]):
        ax[1,j].plot([r[field] for r in diagnostics], color="#086c80", lw=.9)
        ax[1,j].axhline(limit,color="#c75832",ls="--",label="门限")
        ax[1,j].legend()
        ax[1,j].set_title(label,loc="left")
        ax[1,j].set_xlabel("各轨迹顺次拼接后的帧序号")
    fig.savefig(out/"alignment.png")
    plt.close(fig)
    train = [r for r in stats if r["split"] == "train"]
    drift = max(abs(r["contact_x_mm"]) for r in train)
    durations = [r["duration_s"] for r in train]
    source = "、".join(sorted({r["source"] for r in diagnostics}))
    note = (f"读取 {args.input.name}，未注入缺陷。" if args.input else
            f"读取 9.1 仿真示范 {c['input']}，仅在内存副本中按轨迹轮流注入像素跳变、时间偏移或角速度越界。")
    report(out, title="实验 9.2　示教数据的对齐与质量筛选", config=c, headless=args.headless,
           note=note + f"记录来源为 {source}。断线为过滤后缺失的相位点。",
           metrics={"原始帧":len(diagnostics),"剔除帧":n,"保留帧":len(accepted),"留出轨迹":len(held)},
           headers=["示范","集合","剔除 / 总帧","接触时刻 (s)","接触偏差 (mm)","时长 (s)"],
           rows=[[r["demo"],"留出" if r["split"]=="holdout" else "训练",
                  f'{r["discarded"]} / {r["frames"]}', f'{r["contact_s"]:.2f}',
                  f'{r["contact_x_mm"]:+.2f}', f'{r["duration_s"]:.2f}'] for r in stats],
           figures=[("alignment.png","有效轨迹的对齐与原始帧的质量检查")],
           analysis=f'比较 {joint.sum()} 个共同有效网格点，回拧角的跨轨迹标准差均值从 {spread[0]:.2f}° '
                    f'变为 {spread[1]:.2f}°。训练轨迹历时 {min(durations):.2f}–{max(durations):.2f} s，'
                    f'接触时最大横向偏差 {drift:.2f} mm。模型要求接触前对准，操作节奏可变。'
                    "按整条轨迹留出可避免同一动作的相邻帧同时出现在训练集和验收集。")


if __name__ == "__main__":
    main()
