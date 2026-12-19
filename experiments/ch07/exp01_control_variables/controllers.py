"""Chapter 7, experiment 1. Position and attitude control for the ROS simulator."""

import math

import numpy as np
from scipy.spatial.transform import Rotation


def _vector(values, size=3):
    values = np.asarray(values, dtype=float)
    if values.shape != (size,) or not np.isfinite(values).all():
        raise ValueError(f"expected {size} finite components")
    return values


class Controller:
    """One instance per trial. The only PD/PID difference is the attitude integral."""

    def __init__(self, name, gains, dt):
        if name not in ("PD", "PID"):
            raise ValueError("controller must be PD or PID")
        self.dt = float(dt)
        self.mass = float(gains["mass_kg"])
        if not all(math.isfinite(x) and x > 0 for x in (self.dt, self.mass)):
            raise ValueError("dt and mass_kg must be finite and positive")
        self.position_kp = _vector(gains["position_kp"])
        self.position_kd = _vector(gains["position_kd"])
        self.kp = _vector(gains["attitude_kp"])
        self.kd = _vector(gains["attitude_kd"])
        self.ki = _vector(gains["attitude_ki"]) if name == "PID" else np.zeros(3)
        self.attitude_error_rad = np.zeros(3)
        self.limit = _vector(gains["limit"])
        self.bound = _vector(gains["integral_limit"])
        self.integral = np.zeros(3)

    def update(self, position, quaternion_xyzw, velocity_world, omega_body, target_xyz):
        """Return thrust and FLU attitude commands in the selected gain units."""
        # Same outer loop in both trials. Keep the desired thrust axis near upright.
        error = _vector(target_xyz) - _vector(position)
        acceleration = self.position_kp * error - self.position_kd * _vector(velocity_world)
        acceleration[:2] *= min(1.0, 2.2 / max(np.linalg.norm(acceleration[:2]), 1e-9))
        acceleration[2] = 9.81 + np.clip(acceleration[2], -3.5, 4.5)
        body = Rotation.from_quat(_vector(quaternion_xyzw, 4)).as_matrix()
        thrust = self.mass * max(0.0, acceleration @ body[:, 2])

        # Target yaw is zero in map. R.T @ R_des expresses the error in flight_base.
        z = acceleration / np.linalg.norm(acceleration)
        x = np.array([z[2], 0.0, -z[0]])
        x /= np.linalg.norm(x)
        desired = np.column_stack((x, np.cross(z, x), z))
        self.attitude_error_rad = Rotation.from_matrix(body.T @ desired).as_rotvec()
        pd = self.kp * self.attitude_error_rad - self.kd * _vector(omega_body)

        # Clamp the integral in output units and do not wind up against a limit.
        limit = self.limit
        bound = self.bound
        delta = self.ki * self.attitude_error_rad * self.dt
        candidate = np.clip(self.integral + delta, -bound, bound)
        saturated = (pd + candidate) * np.sign(delta) > limit
        self.integral = np.where(saturated, self.integral, candidate)
        output = np.clip(pd + self.integral, -limit, limit)
        return (float(thrust), *output.tolist())
