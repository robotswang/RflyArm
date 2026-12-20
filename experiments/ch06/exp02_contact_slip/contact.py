"""Implicit, single-axis viscous load with Coulomb clamp saturation."""

import csv
import math
import numpy as np


class Detector:
    def __init__(self, cfg):
        self.cfg = cfg
        self.since = None

    def update(self, t, force, torque, speed):
        if force < self.cfg["contact_n"]:
            status = "no_contact"
        elif speed is None:
            status = "unobserved"
        elif speed < self.cfg["speed_threshold_m_s"] or torque < self.cfg["torque_threshold_nm"]:
            status = "below_threshold"
        else:
            if self.since is None:
                self.since = t
            if t - self.since + 1e-9 >= self.cfg["dwell_s"]:
                return "suspected_slip"
            return "pending"
        self.since = None
        return status


def simulate(cfg, drop, feedback):
    rng = np.random.default_rng(cfg["seed"])
    dt, radius = cfg["dt_s"], cfg["radius_m"]
    drag, inertial = cfg["damping_nm_per_rad_s"], cfg["inertia_kg_m2"]/dt
    detector = Detector(cfg)
    angle = speed = force = loss = cached = 0.
    next_camera = 0.
    alarm = None
    records = []
    for i in range(round(cfg["duration_s"]/dt)):
        t = i*dt
        mu = cfg["reduced_mu"] if drop and cfg["drop_start_s"] <= t < cfg["drop_end_s"] else cfg["nominal_mu"]
        # Latch the first warning through this twist. Current commands only use earlier samples.
        adjusting = feedback and alarm is not None
        demand = cfg["normal_n"] + cfg["boost_n"]*adjusting
        force += min(dt/.065, 1.) * (min(demand, cfg["max_force_n"])-force)
        command = cfg["twist_rad_s"] * (cfg["slow_ratio"] if adjusting else 1.) if t >= cfg["twist_start_s"] else 0.
        cap = mu*force*radius
        required = drag*command + inertial*(command-speed)
        torque = np.clip(required, -cap, cap)
        speed = (inertial*speed + torque)/(inertial+drag)
        angle += speed*dt
        relative = radius*abs(command-speed)
        loss += relative*dt
        # Pad velocity and wrist load are noisy observations. The detector never reads mu.
        nf = max(0., force + rng.normal(0., .38))
        tq = abs(torque + rng.normal(0., .006))
        vt = abs(relative + rng.normal(0., .00027))
        state = detector.update(t, nf, tq, vt)
        if state == "suspected_slip" and alarm is None:
            alarm = t
        camera_valid = t >= next_camera-1e-9 and not cfg["drop_start_s"] <= t < cfg["drop_end_s"]
        if t >= next_camera-1e-9:
            next_camera += cfg["camera_period_s"]
        if camera_valid:
            cached = angle
        records.append(dict(t_s=t, mu=mu, command_rad_s=command, measured_rad_s=speed,
                            force_n=nf, torque_nm=tq, capacity_nm=cap, slip_m_s=vt,
                            true_slip_m_s=relative, lost_mm=loss*1000, angle_deg=np.degrees(angle),
                            image_available=int(camera_valid), last_image_deg=np.degrees(cached),
                            detector=state, correcting=int(adjusting)))
    return records, alarm


def replay(path, cfg):
    with path.open(encoding="utf-8-sig", newline="") as f:
        data = list(csv.DictReader(f))
    if not data:
        raise ValueError("Empty replay")
    parsed = []
    previous = -math.inf
    for i, row in enumerate(data, 2):
        t, f, tau, progress = (float(row[k]) for k in ("t_s","force_n","torque_nm","progress_deg"))
        speed = float(row["slip_m_s"] or "nan")
        if not all(map(math.isfinite, (t, f, tau, progress))) or f < 0 or tau < 0 or t <= previous:
            raise ValueError(f"Check force, torque or timestamp at line {i}")
        if math.isinf(speed) or speed < 0:
            raise ValueError(f"Bad slip speed at line {i}")
        parsed.append((t, row["stage"], f, tau, None if math.isnan(speed) else speed, progress))
        previous = t
    free = []
    for t, stage, f, tau, v, a in parsed:
        if f >= cfg["contact_n"]:
            break
        free.append(tau)
    bias = float(np.median(free)) if free else 0.
    detector = Detector(cfg)
    rows = []
    for t, stage, f, tau, v, a in parsed:
        residual = abs(tau-bias)
        rows.append(dict(t_s=t, stage=stage, force_n=f, torque_nm=tau, slip_m_s=v, progress_deg=a,
                         offset_nm=bias, residual_nm=residual, detector=detector.update(t, f, residual, v)))
    return rows
