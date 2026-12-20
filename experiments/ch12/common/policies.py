"""Paired two-route lamp demonstrations and tiny CPU generative policies."""
import csv
import numpy as np
import torch
from torch import nn

# Normalize action residuals, never fitted on held-out scenes.
SCALE = np.array([3.4, 0.6, 2.0])


def calibrate(cfg, path):
    """Optional scale calibration only, not used as labeled training trajectories."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows or any(not r["experiment"].startswith("exp02") for r in rows):
        raise ValueError("Expected the experiment 7.2 trials.csv")
    force, angle = [float(np.median([float(row[col]) for row in rows]))
                    for col in ("peak_contact_n", "rotation_deg")]
    if not 0 < force < cfg["force_limit_n"] or not cfg["success_deg"] < angle <= 50:
        raise ValueError("Reference must contain successful safe manipulation examples")
    cfg.update(reference=path.name, reference_count=len(rows),
               nominal_force_n=force, nominal_twist_deg=angle)


def demonstrations(context, sides, cfg):
    """Absolute commands x,z (mm), angle (deg) in the lamp frame."""
    t = np.linspace(0, 1, cfg["horizon"] + 1)[None, 1:]
    def blend(t):
        a = np.clip(t, 0, 1)
        return a * a * (3 - 2 * a)
    u = blend(t / 0.64)
    x0 = 0.6 * context[:, :1]
    depth = 12.0 + 0.4 * context[:, 1:]
    x = x0 * (1 - u) + np.asarray(sides).reshape(-1, 1) * 3.4 * np.sin(np.pi * u)
    z = (depth + cfg["nominal_force_n"] / cfg["contact_stiffness_n_mm"]) * u
    angle = (cfg["nominal_twist_deg"] + x0) * blend((t - 0.68) / 0.32)
    return np.stack([x, z, angle], axis=-1)


def dataset(cfg):
    limits = {"train_pairs": (4, 256), "test_cases": (2, 256), "horizon": (16, 64),
              "epochs": (10, 4000), "noise_steps": (4, 100)}
    for key, (lo, hi) in limits.items():
        if not isinstance(cfg[key], int) or not lo <= cfg[key] <= hi:
            raise ValueError(f"{key} must be an integer in [{lo}, {hi}]")
    if not (0 < cfg["nominal_force_n"] < cfg["force_limit_n"] and
            0 < cfg["success_deg"] < cfg["nominal_twist_deg"] <= 50 and
            cfg["contact_stiffness_n_mm"] > 0):
        raise ValueError("Check force, angle and stiffness settings")
    rng = np.random.default_rng(cfg["seed"])
    paired = rng.uniform(-1, 1, (cfg["train_pairs"], 2))
    x = np.repeat(paired, 2, axis=0)
    sides = np.tile([-1, 1], cfg["train_pairs"])
    test = np.random.default_rng(cfg["seed"] + 1).uniform(-1, 1, (cfg["test_cases"], 2))
    return x, demonstrations(x, sides, cfg), test


def mlp(inputs, outputs):
    return nn.Sequential(nn.Linear(inputs, 96), nn.SiLU(), nn.Linear(96, 96), nn.SiLU(),
                         nn.Linear(96, outputs))


class Autoregression(nn.Module):
    """First-order continuous AR model with a squared-error conditional mean."""
    def __init__(self, cfg):
        super().__init__()
        self.h = cfg["horizon"]
        self.net = mlp(5 + self.h, 3)

    def forward(self, x, y):
        # Zero is the residual at the virtual start. During training the history
        # comes from the demonstrations, during generation from the model itself.
        times = torch.eye(self.h).expand(len(x), -1, -1)
        state = x[:, None, :].expand(-1, self.h, -1)
        prev = torch.cat([torch.zeros_like(y[:, :1]), y[:, :-1]], dim=1)
        return self.net(torch.cat([state, prev, times], dim=-1))

    def generate(self, x):
        prev = torch.zeros(len(x), 3)
        actions = []
        for t in torch.eye(self.h):
            prev = self.net(torch.cat([x, prev, t.expand(len(x), -1)], dim=1))
            actions.append(prev)
        return torch.stack(actions, dim=1)


class Diffusion(nn.Module):
    """Conditional denoising in action space, with x0 prediction and DDIM sampling."""
    def __init__(self, cfg):
        super().__init__()
        self.steps = cfg["noise_steps"]
        self.h = cfg["horizon"]
        self.net = mlp(self.h*3 + 3, self.h*3)
        t = torch.linspace(0, torch.pi/2, self.steps + 1)
        self.register_buffer("signal", t.cos().clamp(min=0))
        self.register_buffer("noise", t.sin())

    def denoise(self, x, noisy, step):
        obs = torch.cat([x, noisy.flatten(1), step[:, None] / self.steps], dim=1)
        return self.net(obs).reshape_as(noisy)

    def forward(self, x, y):
        s = torch.randint(1, self.steps + 1, (len(y),))
        noisy = self.signal[s, None, None]*y + self.noise[s, None, None]*torch.randn_like(y)
        return self.denoise(x, noisy, s)

    def generate(self, x):
        state = torch.randn(len(x), self.h, 3)
        for i in range(self.steps, 0, -1):
            clean = self.denoise(x, state, torch.full((len(x),), i))
            eps = (state - self.signal[i]*clean) / self.noise[i]
            state = self.signal[i-1]*clean + self.noise[i-1]*eps
        return state


def train_generate(model_cls, cfg, data, repeats=1):
    train, actions, test = data
    torch.set_num_threads(2)
    torch.manual_seed(cfg["seed"])
    model = model_cls(cfg)
    center = actions.mean(axis=0)
    x = torch.tensor(train, dtype=torch.float32)
    y = torch.tensor((actions - center) / SCALE, dtype=torch.float32)
    opt = torch.optim.Adam(model.parameters(), lr=0.003)
    losses = []
    for i in range(cfg["epochs"]):
        loss = (model(x, y) - y).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(dict(policy=model_cls.__name__, epoch=i+1, train_mse=loss.item()))
    model.eval()
    torch.manual_seed(cfg["seed"] + 2)
    with torch.no_grad():
        z = torch.tensor(np.repeat(test, repeats, axis=0), dtype=torch.float32)
        generated = center + model.generate(z).numpy() * SCALE
    if not np.isfinite(generated).all():
        raise ValueError("Non-finite generated command")
    return generated, losses
