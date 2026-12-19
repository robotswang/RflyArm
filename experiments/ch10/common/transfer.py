"""Local alignment and one-turn transfer model. All scene distances are mm."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.signal import fftconvolve

from .lab import load_config, save_csv


FACTORS = dict(nominal="基准", position="位置", texture="背景", light="光照", mass="质量", friction="摩擦")
STAGES = ("定位", "动作", "预测", "成功")
COLORS = ("#2978a0", "#d07c31", "#a34356", "#278370")


def options(here):
    parser = argparse.ArgumentParser(description="Transfer tests for a local bulb-grasp policy")
    from experiments.ch07.common.ros_session import add_session_arguments
    add_session_arguments(parser)
    parser.add_argument("--reference", type=Path, help="Optional chapter 7.2 trials.csv with anchor trials")
    args = parser.parse_args()
    cfg = load_config(here)
    if args.reference:
        with args.reference.open(encoding="utf-8-sig", newline="") as stream:
            anchors = [r for r in csv.DictReader(stream) if r["group"] == "anchor"]
        if not anchors:
            parser.error("expected anchor records")
        cfg.update(reference_deg=float(np.median([float(r["rotation_deg"]) for r in anchors])),
                   reference_n=float(np.median([float(r["peak_contact_n"]) for r in anchors])),
                   reference_file=args.reference.name, reference_rows=len(anchors))
    if cfg["training_seed"] == cfg["acceptance"]["seed"]:
        parser.error("training and acceptance seeds must differ")
    if min(cfg["acceptance"]["cases"], cfg["training_examples"]) < 1 or cfg["ridge"] <= 0:
        parser.error("positive sample counts and ridge regularization required")
    if not 0 < cfg["reference_n"] < cfg["force_limit_n"] or not 0 < cfg["target_deg"] < cfg["reference_deg"]:
        parser.error("check nominal force, turn angle and thresholds")
    if not 0 < cfg["alignment_mm"] < cfg["max_move_mm"]:
        parser.error("invalid move or alignment limit")
    return cfg, args


def scenes(seed, count, jitter, width=0.0, span=None):
    """Nested training ranges share latent draws; acceptance always uses another seed."""
    rng = np.random.default_rng(seed)
    records = []
    for i in range(count):
        x, y = rng.uniform(-jitter, jitter, 2)
        u = rng.uniform(-1, 1, 5)
        scale = {k: width*v for k,v in (span or {}).items()}
        records.append(dict(case=i+1, seed=int(rng.integers(0, 2**31)),
                            x_mm=x, y_mm=y, texture=0.05 + abs(u[0])*scale.get("texture", 0),
                            light=max(0.22, 1+u[1]*scale.get("light", 0)),
                            mass=max(0.50, 1+u[2]*scale.get("mass", 0)),
                            friction=max(0.35, 1+u[3]*scale.get("friction", 0)),
                            noise=0.02+abs(u[4])*scale.get("noise", 0)))
    return records


def lock_cases(out, domain):
    """Keep a reproducible identifier for the ordered evaluation scenarios."""
    raw = json.dumps(domain, sort_keys=True, separators=(",",":"), allow_nan=False)
    save_csv(out/"acceptance.csv", domain)
    return sha256(raw.encode()).hexdigest()


# Monochrome 40 x 40 local image with a circular target and textured background.
PIXEL = 0.65
Y, X = (np.mgrid[:40,:40] - 19.5)*PIXEL
A, B = (np.mgrid[:17,:17] - 8)*PIXEL
KERNEL = np.exp(-0.5*((np.hypot(A, B)-3)/0.53)**2)
KERNEL -= KERNEL.mean()


def observe(r):
    rng = np.random.default_rng(r["seed"])
    angle, phase = rng.uniform(0, 2*np.pi, 2)
    s = X*np.cos(angle)+Y*np.sin(angle)
    texture = 0.5 + 0.33*np.sin(s*0.36 + phase) + 0.17*np.cos(Y*1.3 + phase)
    radius = np.hypot(X-r["x_mm"], Y-r["y_mm"])
    target = np.exp(-0.5*((radius-3)/0.53)**2)
    im = r["light"]*(0.13 + r["texture"]*texture + 0.72*target)
    im = np.clip(im + r["noise"]*rng.standard_normal(im.shape), 0, 1)
    # Bright-area centroid and a zero-mean ring template provide different invariances.
    weights = np.maximum(im-0.46, 0)**2
    center = np.array([(weights*c).sum() for c in (X, Y)]) / max(1e-7, weights.sum())
    scores = fftconvolve(im, KERNEL, mode="same")
    u, v = np.unravel_index(np.argmax(scores), scores.shape)
    matched = np.array([X[u,v], Y[u,v]])
    # A short motion probe and a low-force twist probe measure relative gains.
    mobility = 1/r["mass"] + (0.025 + r["noise"])*rng.normal()
    grip = r["friction"] + (0.025 + r["noise"])*rng.normal()
    return im, np.column_stack([center, matched]), max(mobility, 0.35), max(grip, 0.1)


def fit(cfg, out, name, width=0.0):
    records = scenes(cfg["training_seed"], cfg["training_examples"], cfg["acceptance"]["jitter_mm"],
                     width, cfg.get("span"))
    features, labels, inverse, traction = [], [], [], []
    for r in records:
        _, pair, movement, grip = observe(r)
        features.extend(pair)
        labels.extend([r["x_mm"],r["y_mm"]])
        inverse.append([1, 1/movement-1])
        traction.append([1, grip-1])

    def ridge(x,y):
        x = np.asarray(x)
        return np.linalg.solve(x.T@x + cfg["ridge"]*np.eye(x.shape[1]), x.T@np.asarray(y))

    # Learn localization, inverse displacement command, and twist transfer separately.
    policy = dict(locator=ridge(features, labels), action=ridge(inverse,[r["mass"] for r in records]),
                  predictor=ridge(traction,[r["friction"] for r in records]))
    np.savez(out/f"{name}.npz", **policy)
    save_csv(out/f"{name}_train.csv", records)
    return policy


def infer(cfg, policy, r):
    _, pair, movement, grip = observe(r)
    detected = pair @ policy["locator"]
    correction = float(np.clip(policy["action"] @ [1,1/movement-1], 0.5, 2))
    command = correction*detected
    delta = np.linalg.norm(command)
    command *= min(1, cfg["max_move_mm"]/max(delta,1e-7))
    mu = max(0.1, policy["predictor"] @ [1,grip-1])
    return detected, command, delta, mu


def evaluate(cfg, policy, r):
    detected, command, delta, mu = infer(cfg,policy,r)
    truth = np.array([r["x_mm"],r["y_mm"]])
    loc = np.linalg.norm(detected-truth)
    residual = np.linalg.norm(truth-command/r["mass"])
    contact = residual <= cfg["alignment_mm"]
    applied = min(cfg["reference_n"]/mu, cfg["force_limit_n"])
    forecast = cfg["reference_deg"]*min(1, mu*applied/cfg["reference_n"])
    rotation = cfg["reference_deg"]*min(1, r["friction"]*applied/cfg["reference_n"]) if contact else 0.0
    if not contact:
        stage = "定位" if loc > cfg["alignment_mm"] else "动作"
    elif rotation <= cfg["target_deg"]:
        stage = "预测" if forecast > cfg["target_deg"] else "动作"
    else:
        stage = "成功"
    return dict(**r, loc_mm=loc, residual_mm=residual, command_mm=float(np.linalg.norm(command)),
                move_limited=int(delta>cfg["max_move_mm"]), contact_n=applied if contact else 0.0,
                predicted_deg=forecast, rotation_deg=rotation, stage=stage, success=int(stage=="成功"))


def summarize(rows):
    counts = {s:sum(r["stage"]==s for r in rows) for s in STAGES}
    assert sum(counts.values()) == len(rows)
    return counts, counts["成功"]/len(rows)


def rate_text(rows):
    counts, rate = summarize(rows)
    return f'{counts["成功"]}/{len(rows)} ({rate:.1%})'
