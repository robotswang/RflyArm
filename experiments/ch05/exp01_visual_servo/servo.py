"""Virtual pinhole camera. Pose maps points from the target into optical coordinates."""
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from common.flight import socket, takeoff, state, advance


def landmarks(cfg):
    # Two coaxial rings represent distinguishable socket rim markings.
    phi = np.arange(8)*np.pi/4
    high = np.arange(8) % 2
    r = cfg["radius_m"] * (1 - 0.36*high)
    return np.column_stack([r*np.cos(phi), r*np.sin(phi), cfg["rim_depth_m"]*high])


def camera(cfg):
    f = cfg["width"]*cfg["focal_mm"]/cfg["horizontal_aperture_mm"]
    return np.array([[f, 0., cfg["width"]/2], [0., f, cfg["height"]/2], [0., 0., 1.]])


def project(points, K):
    if np.min(points[:, 2]) <= 0.05:
        raise ValueError("Target outside the camera depth range")
    uvw = points @ K.T
    return uvw[:, :2] / uvw[:, 2:]


def ibvs(measured, target, depths, K, cfg):
    """Use measured depth and the realizable columns of the interaction matrix."""
    f = K[0, 0]
    x, y = ((measured-K[:2, 2])/f).T
    z = np.zeros_like(x)
    Lx = np.stack([-1/depths, z, x/depths, x*y, -1-x*x, y], axis=1)
    Ly = np.stack([z, -1/depths, y/depths, 1+y*y, -x*y, -x], axis=1)
    L = np.stack([Lx, Ly], axis=1).reshape(-1, 6)
    e = ((measured-target)/f).ravel()
    # Gimbal compensates roll/pitch. Only XYZ and yaw can be commanded together.
    L = L[:, [0, 1, 2, 5]]
    action = -cfg["gain"]*np.linalg.solve(L.T @ L + cfg["damping"]**2*np.eye(4), L.T @ e)
    return np.r_[action[:3], 0., 0., action[3]]


def pbvs(measured, points, goal, K, cfg):
    """Reconstruct target pose from image features; no truth pose feedback."""
    valid, rot, xyz = cv2.solvePnP(points, measured, K, None, flags=cv2.SOLVEPNP_ITERATIVE)
    if not valid or xyz[2, 0] <= 0:
        raise RuntimeError("PnP failed to locate the observed target in front of the camera")
    omega = cfg["gain"]*rot.ravel()
    omega[:2] = 0.
    vel = cfg["gain"]*(xyz.ravel()-goal) - np.cross(omega, xyz.ravel())
    return np.r_[vel, omega]


def simulate(sim, center, cfg, mode, bias):
    rng = np.random.default_rng(cfg["seed"])
    K = camera(cfg)
    estimated = K.copy()
    estimated[0, 0] = estimated[1, 1] = K[0, 0]*(1+bias/100)
    target = np.array([0., 0., cfg["goal_distance_m"]])
    points = landmarks(cfg)
    reference = project(points+target, K)  # previously taught reference image
    offset = np.array([0., 0., cfg["camera_offset_m"]])
    ticks = takeoff(sim, cfg, center-offset-np.asarray(cfg["initial_xyz_m"]))
    # Fix a ring of virtual markings in the measured socket frame. Its initial
    # angle relative to the map is a property of the markings, not of the flight.
    mounting = socket(sim)[1].inv()*Rotation.from_euler("z", cfg["mark_yaw_deg"], degrees=True)
    dt = cfg["dt_s"]
    log = []
    count = round(cfg["duration_s"]/dt)
    for k in range(count+1):
        base, frame = state(sim)
        camera_world = Rotation.from_euler("z", frame["yaw_rad"])
        pos, orient = socket(sim)
        rot = camera_world.inv()*orient*mounting
        xyz = camera_world.inv().apply(pos-base-offset)
        observed = rot.apply(points) + xyz
        image = project(observed, K)
        if np.any(image < 0) or np.any(image >= [cfg["width"], cfg["height"]]):
            raise RuntimeError("Lost target from field of view")
        measured = image + rng.normal(scale=cfg["pixel_noise_std"], size=image.shape)
        if mode == "IBVS":
            twist = ibvs(measured, reference, observed[:, 2], estimated, cfg)
        else:
            twist = pbvs(measured, points, target, estimated, cfg)
        v, w = twist[:3], twist[3:]
        for vector, limit in [(v, cfg["linear_limit_mps"]), (w, cfg["angular_limit_rad_s"])]:
            vector *= min(1., limit / max(np.linalg.norm(vector), 1e-12))
        log.append(dict(**frame, socket_z_m=pos[2], control=mode, focal_bias_pct=bias, t_s=k*dt,
                        image_rmse_px=np.sqrt(np.mean(np.sum((image-reference)**2, axis=1))),
                        center_error_px=np.linalg.norm(image.mean(axis=0)-reference.mean(axis=0)),
                        position_mm=np.linalg.norm(xyz-target)*1000, rotation_deg=np.degrees(rot.magnitude()),
                        depth_m=xyz[2], linear_mps=np.linalg.norm(v), angular_rad_s=np.linalg.norm(w)))
        if k < count:
            advance(sim, ticks, log[-1], camera_world.apply(v), w[2])
    if np.linalg.norm(base - center + offset + cfg["initial_xyz_m"]) < .025:
        raise RuntimeError("No measurable response to the visual control commands")
    return log


def ambiguity(cfg):
    """Pure axial and roll offsets leave the centroid invariant for a symmetric target."""
    K = camera(cfg)
    pts = landmarks(cfg)
    goal = cfg["goal_distance_m"]
    ref = project(pts+[0, 0, goal], K)
    test = project(Rotation.from_euler("z", 20, degrees=True).apply(pts)+[0, 0, goal+.1], K)
    return dict(center_shift_px=np.linalg.norm(test.mean(axis=0)-ref.mean(axis=0)),
                depth_change_mm=100, roll_change_deg=20,
                feature_rmse_px=np.sqrt(np.mean(np.sum((test-ref)**2, axis=1))))
