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
import cv2
import numpy as np
from geometry import IDS, intrinsic, observe, infer


def frames(cfg, path):
    with path.open(encoding="utf-8-sig", newline="") as src:
        rows = list(csv.DictReader(src))
    if len(rows) < cfg["pairs"] or len({r["episode_id"] for r in rows}) != 1:
        raise ValueError("Provide at least 'pairs' TCP samples from one episode")
    indices = np.linspace(0, len(rows)-1, num=cfg["pairs"], dtype=int)
    for index in indices:
        row = rows[index]
        tcp = np.array([float(row[f"tcp_{a}_m"]) for a in "xyz"])
        center = tcp + np.asarray(cfg["camera_offset_world_m"])
        # Virtual hand camera with fixed world orientation, marker aligned to map.
        rot = np.radians([cfg["camera_rx_deg"], 0., 0.])
        pos = cv2.Rodrigues(rot)[0] @ (np.asarray(cfg["socket_m"])-center)
        if not np.all(np.isfinite(pos)) or pos[2] <= 0.1:
            raise ValueError(f"Target is outside the usable depth range at step {row['step']}")
        yield row, rot, pos


def compute(cfg, path):
    rng = np.random.default_rng(cfg["seed"])
    K = intrinsic(cfg)
    records, examples = [], []
    for pair, (sample, rot, pos) in enumerate(frames(cfg, path)):
        noise = rng.normal(0, cfg["noise_gray"], (cfg["image_height"], cfg["image_width"]))
        for kind in IDS:
            for occlusion in cfg["occluder_fraction"]:
                image = observe(kind, K, cfg, rot, pos, occlusion, noise)
                result, overlay, estimate = infer(image, K, cfg)
                if pair == 0 and kind == "socket":
                    examples.append((occlusion, overlay, result))
                record = dict(pair=pair, **sample, target=kind, occlusion=occlusion, **result,
                              true_x_m=pos[0], true_y_m=pos[1], true_z_m=pos[2],
                              true_rx=rot[0], true_ry=rot[1], true_rz=rot[2],
                              x_m=None, y_m=None, z_m=None, rx=None, ry=None, rz=None,
                              error_mm=None, error_deg=None)
                if estimate is not None:
                    r, t = estimate
                    delta = cv2.Rodrigues(r)[0] @ cv2.Rodrigues(rot)[0].T
                    angle = np.degrees(np.arccos(np.clip((np.trace(delta)-1)/2, -1, 1)))
                    record.update(x_m=t[0], y_m=t[1], z_m=t[2], rx=r[0], ry=r[1], rz=r[2],
                                  error_mm=np.linalg.norm(t-pos)*1000, error_deg=angle)
                records.append(record)
    return records, examples


def main():
    p = argparse.ArgumentParser(description="Fiducial-based 6-DoF pose and affordance inference")
    p.add_argument("--headless", action="store_true")
    p.add_argument("--trajectory", type=Path, default=HERE/"tcp_sample.csv",
                   help="A single episode of TCP positions, as in tcp_sample.csv")
    args = p.parse_args()
    cfg = load_config(HERE)
    covers = cfg["occluder_fraction"]
    if (cfg["pairs"] < 1 or len(covers) < 2 or sorted(set(covers)) != covers
            or not 0 <= covers[0] < covers[-1] <= 1 or cfg["reprojection_scale_px"] <= 0
            or not 0 <= cfg["min_score"] <= 1):
        p.error("Invalid target count, score scale, thresholds or occlusion fractions")
    cfg["source"] = args.trajectory.name
    records, examples = compute(cfg, args.trajectory)
    out = HERE/"outputs"
    save_csv(out/"poses.csv", records)
    fig, axes = plt.subplots(1, len(covers), figsize=(4*len(covers), 3.4), layout="constrained")
    for ax, (fraction, image, row) in zip(axes, examples):
        ax.imshow(image)
        ax.axis("off")
        verdict = "允许提交候选" if row["accepted"] else "重新观测"
        ax.set_title(f'遮挡带 {fraction:.0%}    评分 {row["confidence"]:.2f}\n{verdict}', fontsize=11)
    fig.savefig(out/"detection.png", dpi=150)
    plt.close(fig)
    table, scores, counts = [], [], []
    def median(rows, key, suffix):
        return f"{np.median([r[key] for r in rows]):.2f} {suffix}" if rows else "无通过样本"
    for cover in covers:
        rows = [r for r in records if r["occlusion"] == cover]
        valid = [r for r in rows if r["accepted"]]
        scores.append(np.mean([r["confidence"] for r in rows]))
        counts.append(len(valid)/len(rows))
        table.append([f"{cover:.0%}", f"{scores[-1]:.3f}", f"{len(valid)}/{len(rows)}",
                      median(valid, "error_mm", "mm"), median(valid, "error_deg", "°")])
    fig, ax = plt.subplots(figsize=(8.5, 3.4), layout="constrained")
    x = np.arange(len(covers))
    ax.bar(x-.18, scores, .36, label="平均评分", color="#097889")
    ax.bar(x+.18, counts, .36, label="通过比例", color="#ce6023")
    ax.set(ylim=(0,1.08), xticks=x, xticklabels=[f"{c:.0%}" for c in covers],
           xlabel="遮挡带相对投影包围框的高度", ylabel="评分或比例")
    ax.legend()
    fig.savefig(out/"confidence.png", dpi=150)
    plt.close(fig)
    valid = [r for r in records if r["accepted"]]
    rejected = len(records)-len(valid)
    wrong = sum(r["predicted"] != r["target"] for r in valid)
    report(out, title="实验 6.1　目标位姿估计与可供性识别", config=cfg,
           metrics={"评估图像": len(records), "需重观测": rejected,
                    "中位平移误差": median(valid, "error_mm", "mm"), "通过后误分类": wrong},
           note=(f"使用 {cfg['source']} 中的 {cfg['pairs']} 个 TCP 采样位置。默认取自第 7 章悬停仿真。"
                 "按手眼相机内参和固定朝向投影标记板，像素为合成灰度图，未读取相机 RGB 话题。"),
           analysis=(f"遮挡带从 {covers[0]:.0%} 增至 {covers[-1]:.0%}，平均评分从 {scores[0]:.3f} 变为 {scores[-1]:.3f}。"
                     "标记减少时，即使局部重投影误差很小，姿态仍可能不稳定。表中位姿误差只统计通过样本。"
                     "灯座可沿局部 Z 轴对准并旋拧，按钮只允许沿法向按压。几何候选不能代替接触确认。"),
           headers=["遮挡带", "平均评分", "通过 / 总数", "中位平移误差", "中位旋转误差"], rows=table,
           figures=[("detection.png", "同一灯座的像素检测与姿态轴，红、绿、蓝分别为 X、Y、Z"),
                    ("confidence.png", "可见点、重投影误差与通过率")], headless=args.headless)
    print("pose", table, "misclassified", wrong)


if __name__ == "__main__":
    main()
