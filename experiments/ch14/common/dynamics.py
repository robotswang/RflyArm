"""Learned latent dynamics for a single finite-duration bulb twist."""
import argparse
from experiments.ch07.common.ros_session import add_session_arguments
import csv
from pathlib import Path

import numpy as np

# Hidden state is [contact normal load (N), speed (deg/s), accumulated turn (deg)].
# Use redundant normalized channels to stand in for opposing pads and encoders.
SCALE = np.array([120., 40., 36.])
SENSOR = np.array([[1., 0., 0.], [0., 1., 0.], [0., 0., 1.], [.48, 0., 0.],
                   [.52, 0., 0.], [0., -.4, 0.], [0., 0., -.6]])


def options(folder, cfg):
    parser = argparse.ArgumentParser(description="World models for a local twisting task")
    add_session_arguments(parser)
    parser.add_argument("--reference", type=Path, help="Experiment 7.2 trials.csv, optional force scaling")
    args = parser.parse_args()
    cfg["reference"] = "config.yaml"
    if args.reference:
        with args.reference.open(encoding="utf-8-sig", newline="") as stream:
            loads = [float(r["peak_contact_n"]) for r in csv.DictReader(stream) if r["group"] == "anchor"]
        if not loads or not np.all(np.isfinite(loads)) or min(loads) <= 0:
            parser.error("Need positive finite anchor loads")
        cfg["nominal_load_n"] = float(np.median(loads))
        cfg["reference"] = args.reference.name + " / anchor"
    if not (0 < cfg["dt_s"] <= .2 and 6 <= cfg["steps"] <= 60 and cfg["ensemble"] >= 2
            and cfg["train_episodes"] >= 8 and cfg["test_pairs"] > 0
            and cfg["target_deg"] > cfg["tolerance_deg"] > 0
            and cfg["force_limit_n"] > 0 and cfg["nominal_load_n"] > 0 and 0 < cfg["contact_n"] < cfg["force_limit_n"]):
        parser.error("Check time horizon, sample counts and thresholds")
    return args


def plant(x, u, stiffness, traction, noise, dt):
    """Numerical model for training and calibration. Never used in planning or policy targets."""
    grip, drive = u
    force = max(0., x[0] + (1-np.exp(-dt/.19)) * (stiffness * grip**1.12 - x[0]) + noise[0])
    coupling = min(1., max(0., (force-15.)/77.))
    speed = max(0., x[1] + (1-np.exp(-dt/.13)) * (40.*drive*traction*coupling - x[1]) + noise[1])
    return np.array([force, speed, x[2] + dt*(x[1]+speed)/2])


def collect(cfg, rng, count):
    trajectories = []
    for _ in range(count):
        stiffness = cfg["nominal_load_n"] * rng.uniform(.92, 1.08)
        traction = rng.uniform(.92, 1.06)
        state = np.array([rng.uniform(0,80), 0., rng.uniform(0.,12.)])
        rows = []
        for k in range(cfg["steps"]):
            if k % 3 == 0:
                action = rng.uniform([.12, 0], [1., 1.])
            nxt = plant(state, action, stiffness, traction, rng.normal(size=2)*[1.,.4], cfg["dt_s"])
            rows.append(np.r_[state, action, nxt])
            state = nxt
        trajectories.append(rows)
    return np.asarray(trajectories)


class Ensemble:
    """Trajectory bootstrap ensemble; each member predicts changes in PCA coordinates."""

    def __init__(self, cfg, rng):
        self.cfg = cfg
        raw = collect(cfg, rng, cfg["train_episodes"])
        observations = self.observe(raw.reshape(-1, 8)[:, :3])
        self.center = observations.mean(axis=0)
        _, _, vectors = np.linalg.svd(observations-self.center, full_matrices=False)
        self.basis = vectors[:3].T
        self.states = self.encode(raw[..., :3])
        self.members = []
        for _ in range(cfg["ensemble"]):
            sampled = raw[rng.integers(len(raw), size=len(raw))].reshape(-1,8)
            z = self.encode(sampled[:, :3])
            delta = self.encode(sampled[:, 5:]) - z
            features = self.features(z, sampled[:, 3:5])
            gram = features.T @ features
            self.members.append(np.linalg.solve(gram + .015*np.eye(len(gram)), features.T @ delta))
        self.members = np.asarray(self.members)
        self.mean = self.members.mean(axis=0)

    @staticmethod
    def observe(x):
        return (x / SCALE) @ SENSOR.T

    def encode(self, x):
        return (self.observe(x)-self.center) @ self.basis

    def decode(self, z):
        return (z @ self.basis[:3].T + self.center[:3]) * SCALE

    @staticmethod
    def features(z, actions):
        w = np.column_stack((z, actions))
        # Polynomial lifting includes interactions between grasp and twist.
        i, j = np.triu_indices(5)
        return np.column_stack((np.ones(len(w)), w, w[:,i]*w[:,j],
                                z**3, z*z*actions[:,1:2], z*actions[:,0:1]*actions[:,1:2]))

    def step(self, z, actions):
        return z + self.features(z, actions) @ self.mean

    def variance(self, z, actions):
        # Mean sample variance across three latent coordinates, in scaled units.
        deltas = self.features(z, actions) @ self.members
        return deltas.var(axis=0, ddof=1).mean(axis=-1)

    def imagine(self, z, actions):
        """Vectorized free rollout. No plant transition or observation correction."""
        state = np.broadcast_to(z, (len(actions), 3))
        predictions = []
        for u in actions.transpose(1,0,2):
            state = self.step(state,u)
            predictions.append(self.decode(state))
        result = np.stack(predictions,axis=1)
        if not np.isfinite(result).all():
            raise RuntimeError("Divergent imagination; reduce horizon")
        return result

    def save(self, out):
        np.savez(out / "ensemble.npz", center=self.center, basis=self.basis, members=self.members)


def objective(paths, actions, cfg):
    """Per-sequence cost. Planning regularizes contact, remaining angle and terminal velocity."""
    f, v, angle = paths.transpose(2,0,1)
    gap = (angle-cfg["target_deg"])/cfg["target_deg"]
    effort = np.square(actions).sum(axis=(1,2))
    return (90*gap[:,-1]**2 + .55*(gap**2).sum(axis=1) + .001*v[:,-1]**2 + .015*effort
            + 6*np.square(np.maximum(0, f-cfg["force_limit_n"])/10).sum(axis=1)
            + 2*np.square(np.minimum(f,0)/10).sum(axis=1))


def evaluate(path, cfg):
    ok = (abs(path[-1,2]-cfg["target_deg"]) <= cfg["tolerance_deg"]
          and np.max(path[:,0]) <= cfg["force_limit_n"])
    return int(ok)
