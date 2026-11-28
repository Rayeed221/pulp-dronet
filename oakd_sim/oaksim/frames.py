"""
Coordinate frames.

MuJoCo world (sim):   x = north/forward-at-spawn, y = west (left), z = up      (FLU / "NWU")
MAVLink LOCAL_NED:    x = north,                  y = east,        z = down
Body (MuJoCo):        x = forward,  y = left,  z = up    (FLU)
Body (MAVLink FRD):   x = forward,  y = right, z = down

yaw_ned = -yaw_mj  (yaw_mj is counter-clockwise about +z, yaw_ned clockwise about +down)
"""

from __future__ import annotations

import math

import numpy as np


def quat_to_mat(q: np.ndarray) -> np.ndarray:
    """MuJoCo quaternion (w, x, y, z) -> 3x3 rotation (body -> world)."""
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def yaw_from_mat(R: np.ndarray) -> float:
    return math.atan2(R[1, 0], R[0, 0])


def euler_from_mat(R: np.ndarray) -> tuple[float, float, float]:
    """roll, pitch, yaw (ZYX) in the FLU world frame."""
    roll = math.atan2(R[2, 1], R[2, 2])
    pitch = -math.asin(max(-1.0, min(1.0, R[2, 0])))
    yaw = math.atan2(R[1, 0], R[0, 0])
    return roll, pitch, yaw


def flu_to_ned(v) -> np.ndarray:
    return np.array([v[0], -v[1], -v[2]], dtype=float)


ned_to_flu = flu_to_ned          # the mapping is its own inverse


def wrap_pi(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi
