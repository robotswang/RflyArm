"""Reduced-order bulb approach and grip. Positions in mm, force in N, dt=0.1 s."""

import csv
import json

import numpy as np


def plant(state, action, response, stiffness, disturbance):
    """Unobserved compliance and nonlinear contact, used only to produce observations."""
    yz = state[:2]
    delta = np.clip(action[:2] - yz, -6, 6)
    position = yz + response * delta + disturbance[:2]
    error = np.linalg.norm(position)
    seating = np.exp(-0.5 * (error / 6.5)**2)
    load = stiffness * seating * max(0, (action[2] - 0.6) / 0.4)**1.12
    force = max(0, state[2] + 0.58 * (load - state[2]) + disturbance[2] * action[2])
    return np.r_[position, force]


def generate(rng, count):
    """Each rollout has independent dynamics and process noise."""
    batch = []
    for _ in range(count):
        response = rng.uniform(0.28, 0.61)
        stiffness = rng.uniform(94, 146)
        state = np.r_[rng.uniform(-12, 12, 2), 0.0]
        states, actions = [state], []
        for t in range(48):
            if t % 6 == 0:
                goal = rng.uniform(-3, 3, 2) if t < 36 else rng.uniform(-11, 11, 2)
                grip = rng.uniform(0.6, 1) if t not in (0, 30) else 0.0
                action = np.r_[goal, grip]
            noise = rng.normal(size=3) * [0.18, 0.16, 1.8]
            state = plant(state, action, response, stiffness, noise)
            actions.append(action)
            states.append(state)
        batch.append((np.asarray(states), np.asarray(actions)))
    return batch


def features(states, actions):
    """An action-conditioned ARX model with radial features around the socket."""
    yz = states[:, :2]
    gap = np.clip(actions[:, :2] - yz, -6, 6)
    force = states[:, 2:3] / 120
    distance_squared = np.sum(yz**2, axis=1, keepdims=True)
    load = np.maximum(0, actions[:, 2:3] - 0.6) / 0.4
    radial = np.exp(-distance_squared / np.array([16, 64, 256]))
    return np.column_stack((np.ones(len(states)), gap, force, load * radial,
                            load**2 * radial, load * radial[:, :1] * (yz * gap)))


def predict(model, states, actions):
    """No ground truth after the start of a forecast."""
    next_states = states + features(states, actions) @ model
    next_states[:, 2] = np.maximum(next_states[:, 2], 0)
    return next_states


def fit(batch):
    x = np.concatenate([features(states[:-1], actions) for states, actions in batch])
    y = np.concatenate([np.diff(states, axis=0) for states, _ in batch])
    return np.linalg.solve(x.T @ x + 0.04 * np.eye(x.shape[1]), x.T @ y)


def forecast_errors(model, batch, horizon):
    """Return all overlapping windows, preserving the trajectory axis."""
    errors = []
    for states, actions in batch:
        count = len(actions) - horizon + 1
        current = states[:count]
        trajectory = []
        for h in range(horizon):
            current = predict(model, current, actions[h:h + count])
            residual = current - states[h + 1:h + 1 + count]
            trajectory.append(np.c_[np.linalg.norm(residual[:, :2], axis=1),
                                    np.abs(residual[:, 2])])
        errors.append(trajectory)
    return np.asarray(errors)


def train(cfg, horizon):
    if not 1 <= horizon <= 36:
        raise ValueError("horizon must be in 1..36")
    if min(cfg["train_rollouts"], cfg["calibration_rollouts"]) < 2:
        raise ValueError("Need at least two trajectories per split")
    if not 0 < cfg["coverage"] < 1:
        raise ValueError("coverage must be in (0,1)")
    train_rng, cal_rng, test_rng = (np.random.default_rng(s)
                                    for s in np.random.SeedSequence(cfg["seed"]).spawn(3))
    model = fit(generate(train_rng, cfg["train_rollouts"]))
    cal = generate(cal_rng, cfg["calibration_rollouts"])
    errors = forecast_errors(model, cal, horizon)
    # Marginal empirical calibration. Overlapping windows are NOT independent.
    widths = np.quantile(errors, cfg["coverage"], axis=(0, 2), method="higher")
    return model, widths, test_rng


def recorded(chapter, horizon):
    """Use a complete local run or the compact Chapter 7 capture, never both."""
    output = chapter.parent / "ch07/exp02_anchor_vs_hover/outputs"
    paths = [d / "trajectory.csv" for d in [output, *sorted(output.glob("wind_y_*"))]
             if (d / "trajectory.csv").is_file() and (d / "config.json").is_file()]
    if not paths:
        paths = [chapter / "exp01_prediction/ch07_contact.csv"]
    for path in paths:
        bundled = path.name == "ch07_contact.csv"
        if not bundled:
            config = json.loads(path.with_name("config.json").read_text(encoding="utf-8"))
            origin = np.array(config["initial_position_m"][1:3]) + np.array(config["grasp"][1:3])
            duration = config["duration_s"]["close"]
        groups = {}
        with path.open(encoding="utf-8-sig") as stream:
            for row in csv.DictReader(stream):
                if row["stage"] in ("close", "twist"):
                    key = (row["experiment"], row["group"], row["seed"], row["episode_id"])
                    groups.setdefault(key, []).append(row)
        for key, rows in groups.items():
            if bundled:
                origin = np.array([float(rows[0][k]) for k in ("origin_y_m", "origin_z_m")])
                duration = float(rows[0]["close_s"])
            times = np.array([float(r["t_s"]) for r in rows])
            if np.any(np.diff(times) <= 0):
                raise ValueError(f"Nonmonotonic time in {key}")
            grid = np.arange(times[0], times[-1] + 1e-8, 0.1)
            if len(grid) <= horizon:
                continue
            xyz = np.array([[float(r[c]) for c in ("tcp_y_m", "tcp_z_m", "contact_n")] for r in rows])
            xyz[:, :2] = (xyz[:, :2] - origin) * 1000
            data = np.stack([np.interp(grid, times, v) for v in xyz.T], axis=1)
            # Chapter 7 logs stages but not finger closure. Reconstruct a nominal ramp.
            closure = np.minimum(1.0, (grid[1:] - times[0]) / duration)
            sample = (data, np.c_[np.zeros((len(closure), 2)), closure])
            yield path.relative_to(chapter.parent).as_posix(), "/".join(key), grid, sample
