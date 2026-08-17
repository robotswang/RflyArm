"""Runtime-only non-physical scene visualization markers."""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from pxr import Gf, UsdGeom, Vt

import isaaclab.utils.math as math_utils

from simulation.world.bulb_state import relative_twist_z
from simulation.config import (
    CEILING_BULB_GRASP_RING_AXIAL_WIDTH_M,
    CEILING_BULB_GRASP_RING_LOCAL_Z_M,
    CEILING_BULB_GRASP_RING_RADIUS_M,
    CEILING_BULB_GRASP_RING_SEGMENTS,
)


@dataclass(frozen=True, slots=True)
class CeilingVisualizationState:
    """One host snapshot shared by all ceiling-bulb visualizations."""

    socket_position: tuple[float, float, float]
    socket_quaternion: tuple[float, float, float, float]
    bulb_position: tuple[float, float, float]
    bulb_quaternion: tuple[float, float, float, float]
    wrapped_angle_rad: float


def sample_ceiling_visualization_state(scene) -> CeilingVisualizationState:
    """Copy socket and bulb poses together in one render-cadence readback."""

    socket_pose = scene["ceiling_socket"].data.root_pose_w
    bulb_pose = scene["ceiling_bulb"].data.root_pose_w
    socket_pose = getattr(socket_pose, "torch", socket_pose)
    bulb_pose = getattr(bulb_pose, "torch", bulb_pose)
    values = torch.cat((socket_pose[0], bulb_pose[0])).detach().cpu().tolist()
    socket_position = tuple(float(value) for value in values[0:3])
    socket_quaternion = tuple(float(value) for value in values[3:7])
    bulb_position = tuple(float(value) for value in values[7:10])
    bulb_quaternion = tuple(float(value) for value in values[10:14])
    return CeilingVisualizationState(
        socket_position=socket_position,
        socket_quaternion=socket_quaternion,
        bulb_position=bulb_position,
        bulb_quaternion=bulb_quaternion,
        wrapped_angle_rad=relative_twist_z(socket_quaternion, bulb_quaternion),
    )


def add_ceiling_angle_markers(stage):
    markers = {}
    colors = {
        "locked": (0.1, 1.0, 0.1),
        "release": (1.0, 0.1, 0.1),
        "current": (1.0, 0.8, 0.05),
    }
    for name, color in colors.items():
        path = f"/World/ceiling_{name}_point"
        if stage.GetPrimAtPath(path).IsValid():
            stage.RemovePrim(path)
        sphere = UsdGeom.Sphere.Define(stage, path)
        sphere.GetRadiusAttr().Set(0.008)
        sphere.GetDisplayColorAttr().Set([Gf.Vec3f(*color)])
        markers[name] = {
            "translate": UsdGeom.Xformable(sphere.GetPrim()).AddTranslateOp(),
            "imageable": UsdGeom.Imageable(sphere.GetPrim()),
        }
    return markers


ARM_EE_MARKER_PATH = "/World/arm_ee_actual_point"
ARM_EE_MARKER_RADIUS_M = 0.015
ARM_EE_MARKER_COLOR = (1.0, 0.1, 0.1)

DEPTH_CAMERA_BODY_MARKER_SCALE_M = (0.045, 0.030, 0.022)
DEPTH_CAMERA_BODY_MARKER_COLOR = (0.12, 0.12, 0.12)


def add_arm_ee_marker(stage):
    """Create the always-visible red marker for the measured gripper TCP."""

    if stage.GetPrimAtPath(ARM_EE_MARKER_PATH).IsValid():
        stage.RemovePrim(ARM_EE_MARKER_PATH)
    sphere = UsdGeom.Sphere.Define(stage, ARM_EE_MARKER_PATH)
    sphere.GetRadiusAttr().Set(ARM_EE_MARKER_RADIUS_M)
    sphere.GetDisplayColorAttr().Set([Gf.Vec3f(*ARM_EE_MARKER_COLOR)])
    imageable = UsdGeom.Imageable(sphere.GetPrim())
    imageable.MakeVisible()
    return {
        "translate": UsdGeom.Xformable(sphere.GetPrim()).AddTranslateOp(),
        "imageable": imageable,
    }


def add_depth_camera_body_marker(stage, camera_prim_path: str):
    """Create a small visual proxy under a camera prim."""

    marker_path = f"{camera_prim_path.rstrip('/')}/body_proxy"
    if stage.GetPrimAtPath(marker_path).IsValid():
        stage.RemovePrim(marker_path)
    cube = UsdGeom.Cube.Define(stage, marker_path)
    cube.GetSizeAttr().Set(1.0)
    prim = cube.GetPrim()
    imageable = UsdGeom.Imageable(prim)
    imageable.GetPurposeAttr().Set(UsdGeom.Tokens.default_)
    imageable.MakeVisible()
    xform = UsdGeom.Xformable(prim)
    translate = xform.AddTranslateOp()
    orient = xform.AddOrientOp()
    scale = xform.AddScaleOp()
    translate.Set(Gf.Vec3d(0.0, 0.0, 0.0))
    orient.Set(Gf.Quatf(1.0, Gf.Vec3f(0.0, 0.0, 0.0)))
    scale.Set(Gf.Vec3f(*DEPTH_CAMERA_BODY_MARKER_SCALE_M))
    cube.GetDisplayColorAttr().Set([Gf.Vec3f(*DEPTH_CAMERA_BODY_MARKER_COLOR)])
    cube.GetDisplayOpacityAttr().Set(Vt.FloatArray([1.0]))
    return {
        "translate": translate,
        "orient": orient,
        "scale": scale,
        "imageable": imageable,
    }


def update_arm_ee_marker(
    marker,
    robot,
    base_body_id: int,
    measured_position_b,
) -> None:
    """Place the measured TCP in world coordinates while keeping it visible.

    ``measured_position_b`` comes from the live PhysX link pose and is expressed
    in the moving ``flight_base`` FLU frame, matching ``/arm/ee_pos``.  It is
    deliberately independent of the latest IK command, so the red sphere shows
    tracking motion and error instead of jumping directly to the goal.
    """

    if measured_position_b is None:
        raise ValueError("A measured TCP position is required for the red marker")
    body_pose = getattr(robot.data.body_link_pose_w, "torch", robot.data.body_link_pose_w)
    body_pose = body_pose[:, int(base_body_id)]
    measured_position_b = torch.as_tensor(
        measured_position_b,
        device=body_pose.device,
        dtype=body_pose.dtype,
    ).reshape(1, 3)
    measured_position_w, _ = math_utils.combine_frame_transforms(
        body_pose[:, :3],
        body_pose[:, 3:7],
        measured_position_b,
    )
    position = measured_position_w[0].detach().cpu().tolist()
    marker["translate"].Set(Gf.Vec3d(*position))
    marker["imageable"].MakeVisible()


def add_ceiling_bulb_grasp_ring(stage):
    """Add a non-physical cyan band on the bulb stem's cylindrical surface."""

    root_path = "/World/ceiling_bulb_grasp_ring"
    if stage.GetPrimAtPath(root_path).IsValid():
        stage.RemovePrim(root_path)
    root = UsdGeom.Xform.Define(stage, root_path)
    root_xform = UsdGeom.Xformable(root)
    translate_op = root_xform.AddTranslateOp()
    orient_op = root_xform.AddOrientOp()

    mesh = UsdGeom.Mesh.Define(stage, "/World/ceiling_bulb_grasp_ring/band")
    half_width = 0.5 * CEILING_BULB_GRASP_RING_AXIAL_WIDTH_M
    local_points = []
    for local_z in (
        CEILING_BULB_GRASP_RING_LOCAL_Z_M - half_width,
        CEILING_BULB_GRASP_RING_LOCAL_Z_M + half_width,
    ):
        for index in range(CEILING_BULB_GRASP_RING_SEGMENTS):
            angle = 2.0 * math.pi * index / CEILING_BULB_GRASP_RING_SEGMENTS
            local_points.append(
                Gf.Vec3f(
                    CEILING_BULB_GRASP_RING_RADIUS_M * math.cos(angle),
                    CEILING_BULB_GRASP_RING_RADIUS_M * math.sin(angle),
                    local_z,
                )
            )
    face_indices = []
    for index in range(CEILING_BULB_GRASP_RING_SEGMENTS):
        next_index = (index + 1) % CEILING_BULB_GRASP_RING_SEGMENTS
        face_indices.extend(
            (
                index,
                next_index,
                CEILING_BULB_GRASP_RING_SEGMENTS + next_index,
                CEILING_BULB_GRASP_RING_SEGMENTS + index,
            )
        )
    mesh.CreatePointsAttr(Vt.Vec3fArray(local_points))
    mesh.CreateFaceVertexCountsAttr(
        Vt.IntArray([4] * CEILING_BULB_GRASP_RING_SEGMENTS)
    )
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(face_indices))
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateDoubleSidedAttr(True)
    mesh.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(0.0, 1.0, 1.0)]))
    mesh.CreateDisplayOpacityAttr(Vt.FloatArray([1.0]))
    return translate_op, orient_op


def update_ceiling_bulb_grasp_ring(
    state: CeilingVisualizationState,
    ring,
) -> None:
    """Follow the physical ceiling bulb explicitly despite Fabric rendering."""

    translate_op, orient_op = ring
    x, y, z, w = state.bulb_quaternion
    translate_op.Set(Gf.Vec3d(*state.bulb_position))
    orient_op.Set(Gf.Quatf(w, Gf.Vec3f(x, y, z)))


def update_ceiling_angle_markers(
    state: CeilingVisualizationState,
    markers,
    show_current=True,
) -> None:
    pos = state.socket_position
    x, y, z, w = state.socket_quaternion

    def world_point(local):
        ox, oy, oz = local
        tx = (
            (1 - 2 * (y * y + z * z)) * ox
            + 2 * (x * y - z * w) * oy
            + 2 * (x * z + y * w) * oz
        )
        ty = (
            2 * (x * y + z * w) * ox
            + (1 - 2 * (x * x + z * z)) * oy
            + 2 * (y * z - x * w) * oz
        )
        tz = (
            2 * (x * z - y * w) * ox
            + 2 * (y * z + x * w) * oy
            + (1 - 2 * (x * x + y * y)) * oz
        )
        return Gf.Vec3d(pos[0] + tx, pos[1] + ty, pos[2] + tz)

    radius, height = 0.035, 0.0
    markers["locked"]["translate"].Set(world_point((radius, 0.0, height)))
    markers["release"]["translate"].Set(world_point((-radius, 0.0, height)))
    current = markers["current"]
    current["translate"].Set(
        world_point(
            (
                radius * math.cos(state.wrapped_angle_rad),
                radius * math.sin(state.wrapped_angle_rad),
                height,
            )
        )
    )
    if show_current:
        current["imageable"].MakeVisible()
    else:
        current["imageable"].MakeInvisible()
