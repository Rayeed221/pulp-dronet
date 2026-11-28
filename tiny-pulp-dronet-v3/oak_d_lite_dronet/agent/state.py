"""
Shared data types for the drone agent.

Conventions (same as run_dronet_oak.py / MAVLink BODY_NED):
    vx  > 0  forward
    vy  > 0  right
    vz  > 0  DOWN   (NED)  -- tools exposed to the LLM use "up" and convert
    yaw > 0  clockwise / nose right  (rad/s)
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field, replace
from typing import Optional

import numpy as np


@dataclass
class Cmd:
    """Body-frame velocity setpoint."""
    vx: float = 0.0
    vy: float = 0.0
    vz: float = 0.0
    yaw: float = 0.0

    def is_zero(self) -> bool:
        return not any((self.vx, self.vy, self.vz, self.yaw))


@dataclass
class Perception:
    """Latest output of the reflex layer (DroNet CNN + stereo depth)."""
    t: float = 0.0                 # host time of last update (0 = never)
    steer: float = 0.0             # DroNet steer  [-1, +1], + = go right
    coll_cnn: float = 0.0          # DroNet collision probability [0, 1]
    depth_mm: float = 0.0          # median depth of central ROI, 0 = unknown
    lateral: float = 0.0           # depth left/right bias, + = go right
    vertical: float = 0.0          # depth top/bottom bias, + = go down
    frame: Optional[np.ndarray] = field(default=None, repr=False)  # 200x200 uint8
    source: str = "none"

    def age(self, now: Optional[float] = None) -> float:
        if not self.t:
            return float("inf")
        return (now if now is not None else time.time()) - self.t

    @property
    def depth_m(self) -> Optional[float]:
        return self.depth_mm / 1000.0 if self.depth_mm > 0 else None

    def summary(self) -> dict:
        return {
            "dronet_steer": round(self.steer, 3),
            "dronet_collision_prob": round(self.coll_cnn, 3),
            "depth_ahead_m": None if self.depth_m is None else round(self.depth_m, 2),
            "more_open_side": ("right" if self.lateral > 0.05 else
                               "left" if self.lateral < -0.05 else "even"),
            "perception_age_s": round(min(self.age(), 99.0), 2),
            "source": self.source,
        }


class PerceptionStore:
    """Thread-safe holder for the latest Perception."""

    def __init__(self):
        self._lock = threading.Lock()
        self._p = Perception()

    def update(self, **kw) -> None:
        kw.setdefault("t", time.time())
        with self._lock:
            self._p = replace(self._p, **kw)

    def get(self) -> Perception:
        with self._lock:
            return self._p
