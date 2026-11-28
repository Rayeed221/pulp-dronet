"""
Safety governor: the last word on every velocity command.

Whatever a skill (or the LLM behind it) asks for, the command passes through
SafetyGovernor.filter() on every control tick. The LLM cannot bypass it.

Rules, in order:
  1. Emergency stop                  -> hover
  2. Perception stale (> stale_s)    -> hover
  3. Hard speed / yaw-rate caps
  4. Forward motion vs. obstacles:
       depth < stop_mm               -> no forward motion
       stop_mm <= depth < slow_mm    -> forward speed scaled down linearly
       DroNet coll > coll_stop       -> no forward motion
       DroNet coll > 0.3             -> forward speed * (1 - coll)
     Yaw is never blocked, so the drone can always turn away.
  5. Altitude ceiling and geofence radius (when a pose is available).
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass, replace
from typing import Optional

from .state import Cmd, Perception


@dataclass
class Limits:
    max_fwd: float = 0.8        # m/s
    max_back: float = 0.3       # m/s  (camera cannot see behind)
    max_lat: float = 0.5        # m/s
    max_vert: float = 0.3       # m/s
    max_yaw: float = 0.8        # rad/s
    slow_mm: float = 2000.0     # matches DroNet training label (2 m)
    stop_mm: float = 1000.0
    coll_stop: float = 0.7
    stale_s: float = 0.5
    max_alt_m: float = 3.0      # ceiling above home
    fence_radius_m: float = 8.0
    require_perception: bool = True


def _clip(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


class SafetyGovernor:
    def __init__(self, limits: Optional[Limits] = None):
        self.limits = limits or Limits()
        self._estop = threading.Event()

    # -- emergency stop ------------------------------------------------------
    def estop(self) -> None:
        self._estop.set()

    def clear_estop(self) -> None:
        self._estop.clear()

    @property
    def estopped(self) -> bool:
        return self._estop.is_set()

    # -- main filter ---------------------------------------------------------
    def filter(self, cmd: Cmd, p: Perception, pose: Optional[dict] = None,
               now: Optional[float] = None) -> tuple[Cmd, list[str]]:
        L = self.limits
        reasons: list[str] = []

        if self._estop.is_set():
            return Cmd(), ["emergency stop active"]

        if L.require_perception and p.age(now) > L.stale_s:
            return Cmd(), ["perception stale - hovering"]

        c = replace(cmd)
        c.vx = _clip(c.vx, -L.max_back, L.max_fwd)
        c.vy = _clip(c.vy, -L.max_lat, L.max_lat)
        c.vz = _clip(c.vz, -L.max_vert, L.max_vert)
        c.yaw = _clip(c.yaw, -L.max_yaw, L.max_yaw)

        # ---- obstacles ahead (only forward motion is restricted) ----------
        if c.vx > 0:
            if p.depth_mm > 0 and p.depth_mm < L.stop_mm:
                c.vx = 0.0
                reasons.append(f"obstacle {p.depth_mm/1000:.2f} m ahead - forward blocked")
            elif p.depth_mm > 0 and p.depth_mm < L.slow_mm:
                k = (p.depth_mm - L.stop_mm) / (L.slow_mm - L.stop_mm)
                c.vx *= k
                reasons.append(f"obstacle {p.depth_mm/1000:.2f} m ahead - slowing")
            if c.vx > 0 and p.coll_cnn > L.coll_stop:
                c.vx = 0.0
                reasons.append(f"DroNet collision {p.coll_cnn:.2f} - forward blocked")
            elif c.vx > 0 and p.coll_cnn > 0.3:
                c.vx *= (1.0 - p.coll_cnn)

        # ---- altitude ceiling / fence (needs a pose) ------------------------
        if pose:
            alt = pose.get("z_up")
            if alt is not None and alt >= L.max_alt_m and c.vz < 0:
                c.vz = 0.0
                reasons.append(f"altitude ceiling {L.max_alt_m:.1f} m")
            x, y, yaw_deg = pose.get("x"), pose.get("y"), pose.get("yaw_deg")
            if None not in (x, y, yaw_deg):
                r = math.hypot(x, y)
                if r >= L.fence_radius_m:
                    yaw = math.radians(yaw_deg)
                    # world velocity of the body command (NED, x north, y east)
                    wx = c.vx * math.cos(yaw) - c.vy * math.sin(yaw)
                    wy = c.vx * math.sin(yaw) + c.vy * math.cos(yaw)
                    if wx * x + wy * y > 0:     # moving further out
                        c.vx = c.vy = 0.0
                        reasons.append(f"geofence {L.fence_radius_m:.1f} m reached")

        return c, reasons
