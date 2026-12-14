"""Single canonical SE(3) coordinate transforms for LiDAR/Ego/World box poses, velocities, and planar headings.

Pure Python (stdlib math only) so both agent/.venv and scene_editing/simengine share the exact same formulas.
Conventions (verified against native_scene_export.py and run_ego_reference.py):
  - l2g = ego2global @ lidar2ego (4x4 rigid transform, orthonormal upper-left 3x3 rotation R_l2g).
  - Box center in LiDAR frame: p_world = l2g @ [x, y, z, 1].
  - Box velocity gt_velocity_3d in LiDAR frame: v_world = R_l2g @ v_lidar; v_lidar = R_l2g.T @ v_world.
  - Box forward direction in LiDAR XY plane: u_lidar = [cos(yaw_l), sin(yaw_l), 0].
    Its true world forward vector is u_world = R_l2g @ u_lidar, whose exact world planar heading is
    h_world = atan2(u_world[1], u_world[0]).
    Mapping h_world into any target LiDAR frame R_dst solves the exact 2x2 system
    R_dst[:2, :2] @ d_l = [cos(h_world), sin(h_world)], conserving world planar heading to machine precision
    even when lidar2ego / ego2global have non-zero roll, pitch, and yaw.
"""
from __future__ import annotations

import math
from typing import Any, Sequence

IDENTITY_4X4: list[list[float]] = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
]


def wrap_angle(rad: float) -> float:
    return math.atan2(math.sin(rad), math.cos(rad))


def mat4_mul(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> list[list[float]]:
    return [
        [sum(float(a[r][k]) * float(b[k][c]) for k in range(4)) for c in range(4)]
        for r in range(4)
    ]


def frame_l2g(frame: dict[str, Any]) -> list[list[float]]:
    e2g = frame.get("ego2global") or IDENTITY_4X4
    l2e = frame.get("lidar2ego") or IDENTITY_4X4
    return mat4_mul(e2g, l2e)


def se3_transform_point(m: Sequence[Sequence[float]], pt: Sequence[float]) -> list[float]:
    x, y, z = float(pt[0]), float(pt[1]), float(pt[2])
    return [
        float(m[0][0]) * x + float(m[0][1]) * y + float(m[0][2]) * z + float(m[0][3]),
        float(m[1][0]) * x + float(m[1][1]) * y + float(m[1][2]) * z + float(m[1][3]),
        float(m[2][0]) * x + float(m[2][1]) * y + float(m[2][2]) * z + float(m[2][3]),
    ]


def se3_inv_transform_point(m: Sequence[Sequence[float]], pt: Sequence[float]) -> list[float]:
    dx = float(pt[0]) - float(m[0][3])
    dy = float(pt[1]) - float(m[1][3])
    dz = float(pt[2]) - float(m[2][3])
    return [
        float(m[0][0]) * dx + float(m[1][0]) * dy + float(m[2][0]) * dz,
        float(m[0][1]) * dx + float(m[1][1]) * dy + float(m[2][1]) * dz,
        float(m[0][2]) * dx + float(m[1][2]) * dy + float(m[2][2]) * dz,
    ]


def se3_rotate_vec(m: Sequence[Sequence[float]], v: Sequence[float]) -> list[float]:
    vx, vy, vz = float(v[0]), float(v[1]), float(v[2])
    return [
        float(m[0][0]) * vx + float(m[0][1]) * vy + float(m[0][2]) * vz,
        float(m[1][0]) * vx + float(m[1][1]) * vy + float(m[1][2]) * vz,
        float(m[2][0]) * vx + float(m[2][1]) * vy + float(m[2][2]) * vz,
    ]


def se3_inv_rotate_vec(m: Sequence[Sequence[float]], v: Sequence[float]) -> list[float]:
    vx, vy, vz = float(v[0]), float(v[1]), float(v[2])
    return [
        float(m[0][0]) * vx + float(m[1][0]) * vy + float(m[2][0]) * vz,
        float(m[0][1]) * vx + float(m[1][1]) * vy + float(m[2][1]) * vz,
        float(m[0][2]) * vx + float(m[1][2]) * vy + float(m[2][2]) * vz,
    ]


def lidar_heading_to_world_planar(l2g: Sequence[Sequence[float]], yaw_lidar: float) -> float:
    """Exact world XY planar heading of a LiDAR-frame box forward axis [cos(yaw_l), sin(yaw_l), 0]."""
    c, s = math.cos(float(yaw_lidar)), math.sin(float(yaw_lidar))
    wx = float(l2g[0][0]) * c + float(l2g[0][1]) * s
    wy = float(l2g[1][0]) * c + float(l2g[1][1]) * s
    return math.atan2(wy, wx)


def world_planar_heading_to_lidar(l2g: Sequence[Sequence[float]], heading_world: float) -> float:
    """Inverse of lidar_heading_to_world_planar: exact LiDAR yaw whose world XY projection matches heading_world."""
    a, b = float(l2g[0][0]), float(l2g[0][1])
    c, d = float(l2g[1][0]), float(l2g[1][1])
    det = a * d - b * c
    wx, wy = math.cos(float(heading_world)), math.sin(float(heading_world))
    if abs(det) > 1e-12:
        lx = (d * wx - b * wy) / det
        ly = (-c * wx + a * wy) / det
        return math.atan2(ly, lx)
    # Degenerate vertical LiDAR plane fallback: project via R^T
    v_l = se3_inv_rotate_vec(l2g, [wx, wy, 0.0])
    return math.atan2(v_l[1], v_l[0])


def box_lidar_to_world(
    l2g: Sequence[Sequence[float]],
    box: Sequence[float],
    vel_3d: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Convert a 7-DoF LiDAR box and optional 3D LiDAR velocity into world frame."""
    b = [float(v) for v in box]
    pos_w = se3_transform_point(l2g, b[:3])
    heading_w = lidar_heading_to_world_planar(l2g, b[6])
    vel_w = se3_rotate_vec(l2g, [float(v) for v in vel_3d[:3]]) if (vel_3d is not None and len(vel_3d) >= 3) else None
    return {
        "pos_world": pos_w,
        "size": b[3:6],
        "heading_world": heading_w,
        "vel_world": vel_w,
    }


def box_world_to_lidar(
    l2g_dst: Sequence[Sequence[float]],
    pos_world: Sequence[float],
    size: Sequence[float],
    heading_world: float,
    vel_world: Sequence[float] | None = None,
) -> tuple[list[float], list[float] | None]:
    """Convert world-frame pose/heading/velocity into target LiDAR frame."""
    pos_l = se3_inv_transform_point(l2g_dst, pos_world)
    yaw_l = world_planar_heading_to_lidar(l2g_dst, heading_world)
    box_l = [pos_l[0], pos_l[1], pos_l[2], float(size[0]), float(size[1]), float(size[2]), yaw_l]
    vel_l = se3_inv_rotate_vec(l2g_dst, vel_world) if vel_world is not None else None
    return box_l, vel_l


def reproject_box_between_lidars(
    orig_l2g: Sequence[Sequence[float]],
    new_l2g: Sequence[Sequence[float]],
    box: Sequence[float],
    vel_3d: Sequence[float] | None = None,
) -> tuple[list[float], list[float] | None]:
    """Reproject a 7-DoF box and optional 3D velocity from orig_l2g to new_l2g, conserving world pose, heading, and 3D velocity."""
    w = box_lidar_to_world(orig_l2g, box, vel_3d)
    return box_world_to_lidar(new_l2g, w["pos_world"], w["size"], w["heading_world"], w["vel_world"])


def lidar_point_to_ego(frame: dict[str, Any], pt_lidar: Sequence[float]) -> list[float]:
    """Transform a 3D point from LiDAR frame to Ego rear-axle frame [lon_m, lat_m, z_m]."""
    l2e = frame.get("lidar2ego") or IDENTITY_4X4
    return se3_transform_point(l2e, pt_lidar)
