"""Translational error estimation with known attitude and landmark association."""
import csv
from pathlib import Path
import numpy as np

AXES = "xyz"
SCENARIOS = ["正常", "GNSS 中断", "弱光", "中断叠加弱光"]


def trajectory(path, cfg):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        points = [r for r in csv.DictReader(f) if r.get("group") == "baseline_PD"]
    if not points:
        raise ValueError("Expected Chapter 7 telemetry with group=baseline_PD")
    seed = points[0]["seed"]
    track = np.array([[float(row[k]) for k in ("t_s", "x_m", "y_m", "z_m")]
                      for row in points if row["seed"] == seed])
    t = track[:, 0] - track[0, 0]
    pos = track[:, 1:]
    source = f"第 7 章 baseline_PD，种子 {seed}"
    if (len(t)<40 or not np.isfinite(pos).all() or not np.isfinite(t).all()
            or np.any(np.diff(t)<=0) or not np.allclose(np.diff(t), t[1], atol=1.e-5)):
        raise ValueError("Need 40+ finite samples at constant dt, ascending time")
    if np.any(pos[:,2]>=cfg["ceiling_m"]-.2) or np.any(pos[:,1]>=cfg["wall_y_m"]):
        raise ValueError("Trajectory outside measurement geometry")
    return t, pos, source


def pixel(p, cfg):
    """Projection of a known target at (0,0,H) into a stabilized upward camera."""
    d = cfg["ceiling_m"] - p[2]
    f = cfg["focal_px"]
    if d <= 0:
        raise ValueError("Filter estimate above the camera landmark")
    uv = np.array([320.,240.]) - f*p[:2]/d
    jac = -f/d*np.array([[1.,0.,p[0]/d],[0.,1.,p[1]/d]])
    return uv, jac


def observations(t, pos, cfg):
    dt = t[1]
    # Average acceleration per interval for the constant-acceleration discretization.
    # Use central differences on velocities to avoid giving the filter positions.
    vel = np.gradient(pos,dt,axis=0,edge_order=2)
    acceleration = np.diff(vel,axis=0)/dt
    rng = np.random.default_rng(cfg["seed"])
    bias = np.array([.026,-.013,.018]) + np.cumsum(
        rng.normal(size=(len(t)-1,3))*cfg["bias_walk"]*np.sqrt(dt), axis=0)
    imu = acceleration+bias+cfg["imu_sd"]*rng.normal(size=acceleration.shape)
    # 2 laser rays, positive Y toward the side wall and positive Z toward ceiling.
    ranges = np.array([cfg["wall_y_m"],cfg["ceiling_m"]])-pos[:,1:]
    return dict(imu=imu, vel0=vel[0], camera_noise=rng.normal(size=(len(t),2)),
                gnss=pos+cfg["gnss_sd"]*rng.normal(size=pos.shape), keep=rng.random(len(t)),
                laser=ranges+cfg["range_sd"]*rng.normal(size=ranges.shape))


def estimate(t, pos, obs, cfg, scenario):
    dt = t[1]
    F = np.eye(9)
    F[:3,3:6] = F[3:6,6:] = dt*np.eye(3)
    F[3:6,6:] *= -1
    F[:3,6:] = -0.5*dt**2*np.eye(3)
    B = np.vstack((.5*dt**2*np.eye(3),dt*np.eye(3),np.zeros((3,3))))
    Q = B@B.T*cfg["imu_sd"]**2
    Q[6:,6:] += dt*np.eye(3)*cfg["bias_walk"]**2
    x = np.r_[obs["gnss"][0],obs["vel0"],np.zeros(3)]
    P = np.diag([cfg["gnss_sd"]**2]*3+[.01**2]*3+[.04**2]*3)
    low, high = np.array(cfg["fault_fraction"])*t[-1]
    for i in range(1,len(t)):
        x = F@x+B@obs["imu"][i-1]
        P = F@P@F.T+Q
        inside = low<=t[i]<high
        gnss_off = scenario in (1,3) and inside
        dark = scenario in (2,3) and inside
        use_gnss = not gnss_off and i%5==0
        use_camera = i%2==0 and (not dark or obs["keep"][i]<cfg["dark_keep"])
        H, residual, variance = [], [], []

        def add(jac, innovation, sd):
            H.extend(jac)
            residual.extend(innovation)
            variance.extend([sd**2]*len(innovation))

        if use_gnss:
            add(np.eye(3), obs["gnss"][i]-x[:3],cfg["gnss_sd"])
        if i%3==0:
            ref = np.array([cfg["wall_y_m"],cfg["ceiling_m"]])-x[1:3]
            add(-np.eye(3)[1:],obs["laser"][i]-ref,cfg["range_sd"])
        if use_camera:
            true_pixel,_ = pixel(pos[i],cfg)
            use_camera = bool(np.all(true_pixel>=0) and np.all(true_pixel<[640,480]))
            if use_camera:
                prediction, J = pixel(x,cfg)
                sd = cfg["pixel_sd"]*(cfg["dark_noise_ratio"] if dark else 1)
                add(J, true_pixel+sd*obs["camera_noise"][i]-prediction,sd)
        if H:
            H = np.pad(H, ((0,0),(0,6)))
            R = np.diag(variance)
            K = np.linalg.solve(H@P@H.T+R,H@P).T
            x += K@residual
            J = np.eye(9)-K@H
            P = J@P@J.T + K@R@K.T
            P = (P+P.T)/2
        if not np.isfinite(x).all() or np.linalg.eigvalsh(P)[0] < -1e-10:
            raise ArithmeticError("Invalid EKF posterior")
        sigma = np.sqrt(np.linalg.eigvalsh(P[:2,:2])[-1])
        # Conservative braking recommendation for assumed available free travel.
        speed = np.sqrt(2*cfg["braking_mps2"]*max(0.,cfg["reserve_m"]-3*sigma))
        diag = {f"p_{a}{b}_m2":P[j,k] for j,a in enumerate(AXES) for k,b in enumerate(AXES) if k>=j}
        xyz = {f"{kind}_{axis}_m":point[k] for kind,point in (("true",pos[i]),("est",x))
               for k,axis in enumerate(AXES)}
        yield dict(case=SCENARIOS[scenario],t_s=t[i],window=int(inside),gnss=int(use_gnss),
                   camera=int(use_camera),lidar=int(i%3==0),error_m=np.linalg.norm(pos[i]-x[:3]),
                   trace_m2=np.trace(P[:3,:3]),sigma_xy_m=sigma,speed_limit_mps=speed,**diag,**xyz)
