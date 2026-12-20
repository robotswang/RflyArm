"""Small closed-loop surrogate for the alignment and twist phase of a lamp task."""

import csv
from pathlib import Path
import statistics

import numpy as np


# (lateral correction in mm, twist command). Action zero is a neutral hold.
ACTIONS = [(u, t) for t in (0, 1) for u in (0, -1, 1, -2, 2)]
LIMIT = 10
GRID = np.arange(-LIMIT, LIMIT + 1)
STYLES = ("#096b80", "#ce5823")


def configure(cfg, reference):
    """Optionally estimate aligned contact and turn scales from 7.2 anchor trials."""
    if reference:
        ref = Path(reference)
        with ref.open(encoding="utf-8-sig", newline="") as f:
            rows = [r for r in csv.DictReader(f) if r["group"] == "anchor" and int(r["success"])]
        if not rows:
            raise ValueError("Reference CSV requires successful anchor rows from experiment 7.2")
        cfg.update(
            nominal_force_n=statistics.median(float(r["peak_contact_n"]) for r in rows),
            nominal_twist_deg=statistics.median(float(r["rotation_deg"]) for r in rows)
            * cfg["step_s"] / 2.4,
            calibration_file=ref.name, calibration_count=len(rows))
    for key in ("training_runs", "test_episodes", "ticks", "expert_episodes", "q_episodes", "start_range_mm"):
        if type(cfg[key]) is not int or cfg[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if cfg["start_range_mm"] > LIMIT or not 0 < cfg["q_learning_rate"] <= 1 or not 0 <= cfg["discount"] < 1:
        raise ValueError("Invalid state grid or Q-learning parameters")
    for key in ("nominal_force_n", "nominal_twist_deg", "stiffness_n_mm", "step_s", "force_limit_n", "success_deg"):
        if not np.isfinite(cfg[key]) or cfg[key] <= 0:
            raise ValueError(f"Invalid model constant: {key}")


def scenario(cfg, seed, *, stress=False):
    """Pre-draw the entire disturbance tape so termination cannot change another run."""
    rng = np.random.default_rng(seed)
    d = cfg["start_range_mm"]
    x = int(rng.integers(-d, d + 1))
    gusts = rng.choice([-1, 0, 1], cfg["ticks"], p=[0.15, 0.70, 0.15])
    if stress:
        # Repeatable offset during an otherwise ordinary tracking episode.
        gusts[cfg["pulse_step"] - 1] = int(rng.choice([-1, 1])) * cfg["pulse_mm"]
    return x, gusts.tolist()


def transition(cfg, x, action, gust):
    u, twist = ACTIONS[action]
    gap = abs(x + u)
    force = (cfg["nominal_force_n"] + cfg["stiffness_n_mm"] * gap) * twist
    unsafe = force > cfg["force_limit_n"]
    turn = cfg["nominal_twist_deg"] * twist * max(0.0, 1 - (gap / 3.0) ** 2)
    nxt = max(-LIMIT, min(x + u + gust, LIMIT))
    reward = turn - 0.6 * gap - 0.1 * u**2 - 8.0 * unsafe
    return nxt, turn, force, reward, unsafe


def evaluate(cfg, policy, seed, *, stress=False, project=None, trace=None):
    x, gusts = scenario(cfg, seed, stress=stress)
    total = angle = peak = 0.0
    changes = increases = violations = 0
    for t, gust in enumerate(gusts, start=1):
        proposed = int(policy[x + LIMIT])
        applied = proposed if project is None else project[x, proposed]
        u, twist = ACTIONS[applied]
        nxt, turn, force, reward, unsafe = transition(cfg, x, applied, gust)
        total += reward
        angle += turn
        peak = max(peak, force)
        changes += proposed != applied
        increases += nxt**2 > x**2
        if stress:
            violations += (x + u)**2 > (1 - cfg["decay"]) * x**2
        if trace is not None:
            trace.append(dict(tick=t, time_s=t * cfg["step_s"], x_mm=x, raw_id=proposed,
                              applied_id=applied, shift_mm=u, twist=twist, gust_mm=gust, next_mm=nxt,
                              force_n=force, turn_deg=angle, unsafe=int(unsafe),
                              changed=int(proposed != applied), reward=reward, V=x**2,
                              nominal_V=(x + u)**2, next_V=nxt**2))
        success = angle > cfg["success_deg"] and not unsafe
        if unsafe or success:
            break
        x = nxt
    return dict(success=int(success), unsafe=int(unsafe), timeout=int(not success and not unsafe),
                steps=t, rotation_deg=angle, peak_n=peak, total_reward=total,
                changes=changes, actual_increases=increases, nominal_violations=violations)


def learn(cfg, method, seed, checkpoints, trace=None):
    """Yield sample counts and policy snapshots for BC or off-policy Q-learning."""
    bc = method == "BC"
    episodes = cfg["expert_episodes" if bc else "q_episodes"]
    table = np.zeros((len(GRID), len(ACTIONS)))
    rng = np.random.default_rng(seed + 45000)
    samples = 0
    for ep in range(1, episodes + 1):
        x, gusts = scenario(cfg, seed + ep)
        angle = 0.0
        for tick, gust in enumerate(gusts, start=1):
            k = x + LIMIT
            if bc:
                # Deterministic teacher: center before requesting a turn.
                action = ACTIONS.index((max(-2, min(-x, 2)), int(abs(x) <= 2)))
                table[k, action] += 1
            else:
                epsilon = max(0.08, 1.0 - ep / (0.85 * episodes))
                if rng.random() < epsilon:
                    action = int(rng.integers(len(ACTIONS)))
                else:
                    action = int(table[k].argmax())
            nxt, delta, force, reward, unsafe = transition(cfg, x, action, gust)
            angle += delta
            done = unsafe or angle > cfg["success_deg"] or tick == cfg["ticks"]
            if not bc:
                future = 0 if done else cfg["discount"] * table[nxt + LIMIT].max()
                table[k, action] += cfg["q_learning_rate"] * (reward + future - table[k, action])
            samples += 1
            if trace is not None:
                trace.append(dict(method=method, train_seed=seed, episode=ep, tick=tick,
                                  x_mm=x, action=action, gust_mm=gust, next_mm=nxt, reward=reward,
                                  force_n=force, unsafe=int(unsafe), angle_deg=angle, done=int(done)))
            if done:
                break
            x = nxt
        if ep in checkpoints:
            policy = table.argmax(axis=1)
            if bc:
                # Conditional empirical likelihood, nearest covered state for unseen bins.
                covered = np.flatnonzero(table.sum(axis=1))
                closest = np.abs(np.arange(len(GRID))[:, None] - covered).argmin(axis=1)
                policy = policy[covered[closest]]
            yield ep, samples, policy


def mean(rows, key):
    return float(np.mean([r[key] for r in rows]))
