"""Forward and inverse kinematics for the flight actuated arm.

The serial geometry is read from ``model/urdf/flight.urdf`` so that the
kinematics cannot silently drift away from the asset.  The USD fixed tendon
closes the passive linkage with ``q4 = q3 - q2``; only joints 1, 2, 3, 5 and 6
are exposed to callers.

The public reduced end-effector pose is the fixed gripper TCP: position,
tool-axis pitch and wrist roll.  It matches the arm's five controllable
degrees of freedom without pretending that an arbitrary six-dimensional
Cartesian pose is reachable.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from simulation.robot.spec import (
    ACTIVE_JOINT_NAMES,
    ARM_TCP_OFFSET_Z_M,
    DEFAULT_ACTIVE_JOINT_LIMITS_RAD,
    SERIAL_JOINT_NAMES,
)


DEFAULT_URDF_PATH = Path(__file__).resolve().parents[2] / "model" / "urdf" / "flight.urdf"

# The collected flight_flu asset rotates the source model by pi around X.
_URDF_TO_FLU = np.diag((1.0, -1.0, -1.0))

class InverseKinematicsError(ValueError):
    """Raised when a reduced end-effector pose has no acceptable IK solution."""


@dataclass(frozen=True, slots=True)
class EndEffectorPose:
    """Reduced pose of the fixed gripper TCP in the flight-base FLU frame."""

    x: float
    y: float
    z: float
    pitch: float
    roll: float

    @property
    def position(self) -> np.ndarray:
        return np.asarray((self.x, self.y, self.z), dtype=float)

    def as_message_data(self) -> list[float]:
        """Return the five-value ROS end-effector pose contract."""

        return [self.x, self.y, self.z, self.pitch, self.roll]


@dataclass(frozen=True, slots=True)
class _JointGeometry:
    origin: np.ndarray
    axis: np.ndarray


def _rpy_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rotation_x = np.asarray(((1.0, 0.0, 0.0), (0.0, cr, -sr), (0.0, sr, cr)))
    rotation_y = np.asarray(((cp, 0.0, sp), (0.0, 1.0, 0.0), (-sp, 0.0, cp)))
    rotation_z = np.asarray(((cy, -sy, 0.0), (sy, cy, 0.0), (0.0, 0.0, 1.0)))
    return rotation_z @ rotation_y @ rotation_x


def _axis_angle_matrix(axis: np.ndarray, angle: float) -> np.ndarray:
    x, y, z = axis
    cosine = math.cos(angle)
    sine = math.sin(angle)
    complement = 1.0 - cosine
    return np.asarray(
        (
            (
                cosine + x * x * complement,
                x * y * complement - z * sine,
                x * z * complement + y * sine,
            ),
            (
                y * x * complement + z * sine,
                cosine + y * y * complement,
                y * z * complement - x * sine,
            ),
            (
                z * x * complement - y * sine,
                z * y * complement + x * sine,
                cosine + z * z * complement,
            ),
        )
    )


def _homogeneous(rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:3, 3] = translation
    return transform


def _wrap_to_pi(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


class FlightArmKinematics:
    """Exact-geometry FK and damped-least-squares IK for flight."""

    def __init__(
        self,
        urdf_path: str | Path = DEFAULT_URDF_PATH,
        joint_limits: dict[str, tuple[float, float]] | None = None,
        position_tolerance_m: float = 2.0e-3,
        pitch_tolerance_rad: float = 1.0e-2,
        pitch_offset_rad: float = 0.0,
        tcp_offset_z_m: float = ARM_TCP_OFFSET_Z_M,
    ) -> None:
        self.urdf_path = Path(urdf_path)
        self._geometry = self._load_geometry(self.urdf_path)
        limits = joint_limits or DEFAULT_ACTIVE_JOINT_LIMITS_RAD
        self.lower_limits = np.asarray([limits[name][0] for name in ACTIVE_JOINT_NAMES])
        self.upper_limits = np.asarray([limits[name][1] for name in ACTIVE_JOINT_NAMES])
        self.position_tolerance_m = float(position_tolerance_m)
        self.pitch_tolerance_rad = float(pitch_tolerance_rad)
        if self.position_tolerance_m <= 0.0 or self.pitch_tolerance_rad <= 0.0:
            raise ValueError("IK tolerances must be positive")
        self.tcp_offset_z_m = float(tcp_offset_z_m)
        if not math.isfinite(self.tcp_offset_z_m):
            raise ValueError("tcp_offset_z_m must be finite")
        self.set_pitch_offset(pitch_offset_rad)

    def set_pitch_offset(self, pitch_offset_rad: float) -> None:
        """Set the fixed URDF-link-to-asset pitch calibration."""

        offset = float(pitch_offset_rad)
        if not math.isfinite(offset):
            raise ValueError("Pitch offset must be finite")
        self.pitch_offset_rad = offset

    @staticmethod
    def _load_geometry(path: Path) -> tuple[_JointGeometry, ...]:
        if not path.is_file():
            raise FileNotFoundError(f"Flight arm URDF not found: {path}")
        root = ET.parse(path).getroot()
        joints = {element.attrib.get("name"): element for element in root.findall("joint")}
        geometry = []
        for name in SERIAL_JOINT_NAMES:
            if name not in joints:
                raise ValueError(f"Required serial joint {name!r} is missing from {path}")
            joint = joints[name]
            origin_element = joint.find("origin")
            axis_element = joint.find("axis")
            xyz = np.fromstring(
                origin_element.attrib.get("xyz", "0 0 0") if origin_element is not None else "0 0 0",
                sep=" ",
            )
            rpy = np.fromstring(
                origin_element.attrib.get("rpy", "0 0 0") if origin_element is not None else "0 0 0",
                sep=" ",
            )
            axis = np.fromstring(
                axis_element.attrib.get("xyz", "1 0 0") if axis_element is not None else "1 0 0",
                sep=" ",
            )
            if xyz.shape != (3,) or rpy.shape != (3,) or axis.shape != (3,):
                raise ValueError(f"Malformed geometry for joint {name!r} in {path}")
            axis_norm = float(np.linalg.norm(axis))
            if axis_norm <= 1.0e-12:
                raise ValueError(f"Joint {name!r} has a zero axis in {path}")
            geometry.append(
                _JointGeometry(
                    origin=_homogeneous(_rpy_matrix(*rpy), xyz),
                    axis=axis / axis_norm,
                )
            )
        return tuple(geometry)

    @staticmethod
    def _validated_joints(joint_positions: np.ndarray | list[float]) -> np.ndarray:
        joints = np.asarray(joint_positions, dtype=float)
        if joints.shape != (len(ACTIVE_JOINT_NAMES),):
            raise ValueError(
                f"Expected {len(ACTIVE_JOINT_NAMES)} active joint positions, got {joints.shape}"
            )
        if not np.isfinite(joints).all():
            raise ValueError("Joint positions must be finite")
        return joints

    def forward_link6_matrix(
        self, joint_positions: np.ndarray | list[float]
    ) -> np.ndarray:
        """Return the ``arm_link6`` transform in the flight-base FLU frame."""

        joints = self._validated_joints(joint_positions)
        q1, q2, q3, q5, q6 = joints
        # USD fixed tendon: q2 - q3 + q4 = 0.
        serial_positions = (q1, q2, q3, q3 - q2, q5, q6)
        transform = np.eye(4)
        for geometry, angle in zip(self._geometry, serial_positions):
            rotation = _homogeneous(_axis_angle_matrix(geometry.axis, angle), np.zeros(3))
            transform = transform @ geometry.origin @ rotation
        flu_transform = transform.copy()
        flu_transform[:3, 3] = _URDF_TO_FLU @ transform[:3, 3]
        flu_transform[:3, :3] = _URDF_TO_FLU @ transform[:3, :3]
        return flu_transform

    def forward_matrix(self, joint_positions: np.ndarray | list[float]) -> np.ndarray:
        """Return the fixed gripper-TCP transform in the FLU base frame."""

        link6_transform = self.forward_link6_matrix(joint_positions)
        tcp_offset_link6 = np.asarray((0.0, 0.0, self.tcp_offset_z_m))
        tcp_transform = link6_transform.copy()
        tcp_transform[:3, 3] += link6_transform[:3, :3] @ tcp_offset_link6
        return tcp_transform

    def forward(self, joint_positions: np.ndarray | list[float]) -> EndEffectorPose:
        """Compute the reduced end-effector pose from active joint positions."""

        joints = self._validated_joints(joint_positions)
        transform = self.forward_matrix(joints)
        tool_axis = transform[:3, 2]
        raw_pitch = math.atan2(float(tool_axis[2]), math.hypot(*tool_axis[:2]))
        pitch = _wrap_to_pi(raw_pitch + self.pitch_offset_rad)
        return EndEffectorPose(
            x=float(transform[0, 3]),
            y=float(transform[1, 3]),
            z=float(transform[2, 3]),
            pitch=pitch,
            roll=float(joints[4]),
        )

    def forward_raw(self, joint_positions: np.ndarray | list[float]) -> EndEffectorPose:
        """Compute FK without the runtime asset pitch calibration."""

        joints = self._validated_joints(joint_positions)
        transform = self.forward_matrix(joints)
        tool_axis = transform[:3, 2]
        pitch = math.atan2(float(tool_axis[2]), math.hypot(*tool_axis[:2]))
        return EndEffectorPose(
            x=float(transform[0, 3]),
            y=float(transform[1, 3]),
            z=float(transform[2, 3]),
            pitch=pitch,
            roll=float(joints[4]),
        )

    def _task_vector(self, joints: np.ndarray) -> np.ndarray:
        pose = self.forward(joints)
        return np.asarray((pose.x, pose.y, pose.z, pose.pitch))

    def _task_error(self, target: np.ndarray, current: np.ndarray) -> np.ndarray:
        error = target - current
        error[3] = 0.20 * _wrap_to_pi(float(target[3] - current[3]))
        return error

    def _candidate_seeds(self, target: EndEffectorPose, seed: np.ndarray) -> list[np.ndarray]:
        heading = _wrap_to_pi(math.atan2(target.y, target.x) - math.pi / 2.0)
        base_guesses = (
            (seed[1], seed[2], seed[3]),
            (0.0, 0.0, 0.0),
            (-0.45, 0.55, 0.0),
            (0.25, -0.35, 0.0),
            (-0.35, -0.25, 0.45),
            (0.20, 0.60, -0.45),
        )
        candidates = [seed.copy()]
        for q2, q3, q5 in base_guesses:
            candidate = np.asarray((heading, q2, q3, q5, target.roll), dtype=float)
            candidates.append(np.clip(candidate, self.lower_limits, self.upper_limits))
        return candidates

    def _refine_candidate(
        self,
        target_task: np.ndarray,
        initial: np.ndarray,
        roll: float,
        position_tolerance_m: float | None = None,
        pitch_tolerance_rad: float | None = None,
    ) -> tuple[np.ndarray, float, float]:
        joints = np.clip(initial.copy(), self.lower_limits, self.upper_limits)
        joints[4] = roll
        position_tolerance = (
            self.position_tolerance_m
            if position_tolerance_m is None
            else float(position_tolerance_m)
        )
        pitch_tolerance = (
            self.pitch_tolerance_rad
            if pitch_tolerance_rad is None
            else float(pitch_tolerance_rad)
        )
        damping = 2.0e-3
        finite_difference = 1.0e-5

        for _ in range(120):
            current = self._task_vector(joints)
            position_error = float(np.linalg.norm(target_task[:3] - current[:3]))
            pitch_error = abs(_wrap_to_pi(float(target_task[3] - current[3])))
            if (
                position_error <= position_tolerance
                and pitch_error <= pitch_tolerance
            ):
                return joints, position_error, pitch_error

            error = self._task_error(target_task, current)
            jacobian = np.empty((4, 4))
            for column in range(4):
                plus = joints.copy()
                minus = joints.copy()
                plus[column] += finite_difference
                minus[column] -= finite_difference
                plus_task = self._task_vector(plus)
                minus_task = self._task_vector(minus)
                derivative = (plus_task - minus_task) / (2.0 * finite_difference)
                derivative[3] = (
                    0.20
                    * _wrap_to_pi(float(plus_task[3] - minus_task[3]))
                    / (2.0 * finite_difference)
                )
                jacobian[:, column] = derivative

            normal = jacobian.T @ jacobian + damping * damping * np.eye(4)
            step = np.linalg.solve(normal, jacobian.T @ error)
            step_norm = float(np.linalg.norm(step))
            if step_norm > 0.25:
                step *= 0.25 / step_norm

            previous_cost = float(error @ error)
            accepted = False
            scale = 1.0
            for _ in range(8):
                proposal = joints.copy()
                proposal[:4] += scale * step
                proposal = np.clip(proposal, self.lower_limits, self.upper_limits)
                proposal[4] = roll
                proposal_error = self._task_error(target_task, self._task_vector(proposal))
                if float(proposal_error @ proposal_error) < previous_cost:
                    joints = proposal
                    accepted = True
                    break
                scale *= 0.5
            if not accepted:
                break

        final = self._task_vector(joints)
        return (
            joints,
            float(np.linalg.norm(target_task[:3] - final[:3])),
            abs(_wrap_to_pi(float(target_task[3] - final[3]))),
        )

    def solve(
        self,
        target: EndEffectorPose,
        seed: np.ndarray | list[float],
    ) -> np.ndarray:
        """Solve IK near ``seed`` and return five active joint coordinates.

        Multiple deterministic seeds are attempted to avoid rejecting a valid
        command solely because the measured configuration is near a singularity.
        The solution is accepted only after an FK residual check.
        """

        target_values = np.asarray(
            (target.x, target.y, target.z, target.pitch, target.roll), dtype=float
        )
        if not np.isfinite(target_values).all():
            raise InverseKinematicsError("End-effector target must be finite")
        measured_seed = self._validated_joints(seed)
        roll_lower, roll_upper = self.lower_limits[4], self.upper_limits[4]
        if target.roll < roll_lower or target.roll > roll_upper:
            raise InverseKinematicsError(
                f"roll={target.roll:.5f} rad is outside [{roll_lower:.5f}, {roll_upper:.5f}]"
            )

        target_task = np.asarray((target.x, target.y, target.z, target.pitch), dtype=float)
        accepted: list[tuple[float, np.ndarray]] = []
        closest: tuple[float, float] | None = None
        for candidate in self._candidate_seeds(target, measured_seed):
            solution, position_error, pitch_error = self._refine_candidate(
                target_task, candidate, target.roll
            )
            residual = position_error + 0.20 * pitch_error
            if closest is None or residual < closest[0] + 0.20 * closest[1]:
                closest = (position_error, pitch_error)
            if (
                position_error <= self.position_tolerance_m
                and pitch_error <= self.pitch_tolerance_rad
            ):
                joint_distance = float(np.linalg.norm(solution - measured_seed))
                accepted.append((joint_distance, solution))

        if not accepted:
            position_error, pitch_error = closest or (math.inf, math.inf)
            raise InverseKinematicsError(
                "No IK solution within limits; closest FK residual was "
                f"{position_error:.4f} m and {pitch_error:.4f} rad"
            )
        accepted.sort(key=lambda item: item[0])
        return accepted[0][1].copy()

    def solve_continuous(
        self,
        target: EndEffectorPose,
        seed: np.ndarray | list[float],
    ) -> np.ndarray:
        """Solve a nearby Cartesian trajectory sample with branch continuity.

        A Cartesian trajectory supplies densely spaced targets, so its previous
        joint solution should remain on the desired IK branch.  Trying that
        seed first avoids evaluating every global fallback seed on every
        physics step.  If the local refinement cannot meet the normal FK
        residual tolerances, the full robust solver is retained as a fallback.
        """

        measured_seed = self._validated_joints(seed)
        target_values = np.asarray(
            (target.x, target.y, target.z, target.pitch, target.roll), dtype=float
        )
        if not np.isfinite(target_values).all():
            raise InverseKinematicsError("End-effector target must be finite")
        roll_lower, roll_upper = self.lower_limits[4], self.upper_limits[4]
        if target.roll < roll_lower or target.roll > roll_upper:
            raise InverseKinematicsError(
                f"roll={target.roll:.5f} rad is outside "
                f"[{roll_lower:.5f}, {roll_upper:.5f}]"
            )

        target_task = np.asarray((target.x, target.y, target.z, target.pitch), dtype=float)
        solution, position_error, pitch_error = self._refine_candidate(
            target_task,
            measured_seed,
            target.roll,
            position_tolerance_m=min(self.position_tolerance_m, 1.0e-5),
            pitch_tolerance_rad=min(self.pitch_tolerance_rad, 1.0e-4),
        )
        if (
            position_error <= self.position_tolerance_m
            and pitch_error <= self.pitch_tolerance_rad
        ):
            return solution.copy()
        return self.solve(target, measured_seed)


__all__ = [
    "ACTIVE_JOINT_NAMES",
    "ARM_TCP_OFFSET_Z_M",
    "DEFAULT_ACTIVE_JOINT_LIMITS_RAD",
    "EndEffectorPose",
    "FlightArmKinematics",
    "InverseKinematicsError",
]
