from __future__ import annotations

import math
from typing import Optional

import numpy as np


def T_from(R: np.ndarray, p) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = p
    return T


def rotz(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def rot_rpy(r: float, p: float, y: float) -> np.ndarray:
    cr, sr, cp, sp = math.cos(r), math.sin(r), math.cos(p), math.sin(p)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    return rotz(y) @ Ry @ Rx


class SlamBackend:
    """update() is called once per camera frame and returns the estimated world_T_body."""
    name = "base"

    def update(self, core, bundle, depth_mm: np.ndarray, imu: list) -> Optional[np.ndarray]:
        raise NotImplementedError

    def info(self) -> dict:
        return {}

    def close(self) -> None:
        pass


class GroundTruth(SlamBackend):
    name = "gt"

    def update(self, core, bundle, depth_mm, imu):
        return T_from(core.R, core.pos)


class SimVIO(SlamBackend):
    """
    Ground truth corrupted like a decent stereo-inertial VIO:
      * position drift: random walk scaled by distance travelled (default 1 % of distance)
      * yaw drift: random walk scaled by rotation and time; roll/pitch stay observable (gravity)
      * extra drift when the depth image is mostly invalid (smoke, blank walls, darkness)
      * optional "loop closures": when the drone returns within 1 m of a pose it saw more than
        20 s ago, part of the accumulated drift is removed (what RTABMapSLAM would do)
    """
    name = "simvio"

    def __init__(self, drift_pct: float = 1.0, yaw_drift_deg_per_min: float = 1.5,
                 loop_closure: bool = True, seed: int = 0):
        self.rng = np.random.default_rng(seed)
        self.k = drift_pct / 100.0
        self.kyaw = math.radians(yaw_drift_deg_per_min) / 60.0
        self.loop = loop_closure
        self.err_p = np.zeros(3)
        self.err_yaw = 0.0
        self._last = None
        self._keyframes: list[tuple[float, np.ndarray]] = []
        self.closures = 0
        self.distance = 0.0

    def update(self, core, bundle, depth_mm, imu):
        p, R, t = core.pos, core.R, core.t
        if self._last is not None:
            lp, lyaw, lt = self._last
            d = float(np.linalg.norm(p - lp))
            dyaw = abs(math.atan2(R[1, 0], R[0, 0]) - lyaw)
            dt = max(1e-3, t - lt)
            valid = float((depth_mm > 0).mean()) if depth_mm is not None else 1.0
            degrade = 1.0 + 4.0 * max(0.0, 0.4 - valid) / 0.4             # 1x .. 5x when blind
            self.err_p += self.rng.normal(0, self.k * degrade * max(d, 1e-3), 3) * np.array([1, 1, 0.5])
            self.err_yaw += self.rng.normal(0, self.kyaw * math.sqrt(dt) + 0.002 * dyaw) * degrade
            self.distance += d
        self._last = (p.copy(), math.atan2(R[1, 0], R[0, 0]), t)
        if self.loop:
            for kt, kp in self._keyframes:
                if t - kt > 20 and np.linalg.norm(kp - p) < 1.0:
                    self.err_p *= 0.3
                    self.err_yaw *= 0.3
                    self.closures += 1
                    self._keyframes = [(tt, pp) for tt, pp in self._keyframes if t - tt < 5]
                    break
            if not self._keyframes or np.linalg.norm(self._keyframes[-1][1] - p) > 1.5:
                self._keyframes.append((t, p.copy()))
        Rerr = rotz(self.err_yaw)
        return T_from(Rerr @ R, Rerr @ p + self.err_p)

    def info(self):
        return {"drift_m": round(float(np.linalg.norm(self.err_p)), 3),
                "yaw_err_deg": round(math.degrees(self.err_yaw), 2), "loop_closures": self.closures}


def make_backend(kind: str, core, seed: int = 0, **kw) -> SlamBackend:
    if kind == "gt":
        return GroundTruth()
    if kind == "simvio":
        return SimVIO(seed=seed, **kw)
    if kind == "rtabmap":
        from .rtabmap_bridge import RtabmapBridge
        return RtabmapBridge(core, **kw)
    raise ValueError(f"unknown slam backend '{kind}' (gt | simvio | rtabmap)")
