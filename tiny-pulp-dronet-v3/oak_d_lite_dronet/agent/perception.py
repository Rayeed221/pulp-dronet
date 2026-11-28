"""
Perception sources that feed the PerceptionStore.

    OakPerception  the real reflex layer: tiny-PULP-DroNet blob on the MyriadX
                   VPU + StereoDepth, built with run_dronet_oak.build_pipeline()
                   (so the camera code is shared with the standalone runner).
    SimPerception  ray-cast depth + a synthetic DroNet-like signal in a 2-D
                   world of walls and pillars, driven by a SimBackend pose.
"""

from __future__ import annotations

import math
import threading
import time
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from .state import PerceptionStore


# ---------------------------------------------------------------------------
# Real OAK-D Lite
# ---------------------------------------------------------------------------
class OakPerception(threading.Thread):
    def __init__(self, store: PerceptionStore, blob_path: Path, use_depth: bool = True,
                 display: bool = False, status_fn: Optional[Callable[[], str]] = None):
        super().__init__(daemon=True, name="oak-perception")
        self.store, self.blob_path, self.use_depth = store, Path(blob_path), use_depth
        self.display, self.status_fn = display, status_fn
        self.ready = threading.Event()
        self.error: Optional[BaseException] = None
        self._halt = threading.Event()

    def stop(self) -> None:
        self._halt.set()

    def run(self) -> None:
        try:
            self._run()
        except BaseException as exc:        # surface errors to the main thread
            self.error = exc
            self.ready.set()

    def _run(self) -> None:
        import cv2
        import run_dronet_oak as rdo        # same directory as run_agent.py

        if not self.blob_path.exists():
            raise FileNotFoundError(f"blob not found: {self.blob_path}")
        pipeline, q_nn, q_prev, q_depth = rdo.build_pipeline(self.blob_path,
                                                             use_depth=self.use_depth)
        pipeline.start()
        self.ready.set()
        canvas = np.zeros((rdo.DISP_H, rdo.DISP_W, 3), dtype=np.uint8)
        depth_mm = lateral = vertical = 0.0
        steer = coll = 0.0
        gray = None
        try:
            while pipeline.isRunning() and not self._halt.is_set():
                nn_data = q_nn.tryGet()
                frame = q_prev.tryGet()
                depth_data = q_depth.tryGet() if q_depth else None

                if depth_data is not None:
                    d = depth_data.getCvFrame()
                    depth_mm = rdo.get_center_depth_mm(d)
                    lateral = rdo.get_horizontal_bias(d)
                    vertical = rdo.get_vertical_bias(d)
                if frame is not None:
                    gray = frame.getCvFrame()
                if nn_data is not None:
                    steer = float(np.clip(nn_data.getTensor("steer").flat[0], -1, 1))
                    coll = float(np.clip(nn_data.getTensor("coll").flat[0], 0, 1))
                    self.store.update(steer=steer, coll_cnn=coll, depth_mm=depth_mm,
                                      lateral=lateral, vertical=vertical,
                                      frame=gray, source="oak-d-lite")

                if self.display:
                    if gray is not None:
                        up = cv2.resize(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR),
                                        (rdo.DISP_W, rdo.MODEL_INPUT_SIZE * rdo.DISP_SCALE),
                                        interpolation=cv2.INTER_NEAREST)
                        canvas[: rdo.MODEL_INPUT_SIZE * rdo.DISP_SCALE] = up
                    override = self.use_depth and 0 < depth_mm < rdo.DEPTH_COLLISION_MM
                    rdo.draw_overlay(canvas, steer, lateral, vertical,
                                     1.0 if override else coll, coll, depth_mm, 0.0, override)
                    if self.status_fn:
                        cv2.putText(canvas, self.status_fn()[:60], (10, rdo.DISP_H - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 200), 1)
                    cv2.imshow("DroNet Agent - OAK-D Lite", canvas)
                # DepthAI watchdog needs this every iteration (see CLAUDE.md)
                cv2.waitKey(1)
                if nn_data is None and frame is None and depth_data is None:
                    time.sleep(0.002)
        finally:
            pipeline.stop()
            if self.display:
                cv2.destroyAllWindows()


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------
def _ray_circle(ox, oy, dx, dy, cx, cy, r) -> float:
    fx, fy = ox - cx, oy - cy
    b = fx * dx + fy * dy
    c = fx * fx + fy * fy - r * r
    disc = b * b - c
    if disc < 0:
        return math.inf
    t = -b - math.sqrt(disc)
    return t if t > 0 else math.inf


def _ray_segment(ox, oy, dx, dy, x1, y1, x2, y2) -> float:
    ex, ey = x2 - x1, y2 - y1
    den = dx * ey - dy * ex
    if abs(den) < 1e-9:
        return math.inf
    t = ((x1 - ox) * ey - (y1 - oy) * ex) / den
    u = ((x1 - ox) * dy - (y1 - oy) * dx) / den
    return t if t > 0 and 0 <= u <= 1 else math.inf


class SimWorld:
    """Walls (segments) and pillars (circles) in a north/east plane."""

    def __init__(self, walls=None, pillars=None, labels=None):
        self.walls = walls or []
        self.pillars = pillars or []      # (x, y, r)
        self.labels = labels or {}        # pillar index -> description for "look"

    @classmethod
    def default_room(cls) -> "SimWorld":
        h = 5.0                           # 10 x 10 m room centred on home
        walls = [(-h, -h, h, -h), (h, -h, h, h), (h, h, -h, h), (-h, h, -h, -h)]
        pillars = [(3.0, 0.1, 0.45), (-1.5, 2.5, 0.6), (1.0, -3.0, 0.5)]
        labels = {0: "a grey concrete pillar", 1: "a stack of wooden boxes",
                  2: "a red fire extinguisher cabinet"}
        return cls(walls, pillars, labels)

    def raycast(self, x, y, heading, max_range=10.0) -> tuple[float, Optional[int]]:
        dx, dy = math.cos(heading), math.sin(heading)
        best, hit = max_range, None
        for w in self.walls:
            t = _ray_segment(x, y, dx, dy, *w)
            if t < best:
                best, hit = t, None
        for i, p in enumerate(self.pillars):
            t = _ray_circle(x, y, dx, dy, *p)
            if t < best:
                best, hit = t, i
        return best, hit


class SimPerception(threading.Thread):
    """Publishes depth / DroNet-like outputs from a SimBackend pose at ~30 Hz."""

    FOV = math.radians(73)       # roughly the OV9282 horizontal FOV

    def __init__(self, store: PerceptionStore, backend, world: Optional[SimWorld] = None,
                 rate_hz: float = 30.0):
        super().__init__(daemon=True, name="sim-perception")
        self.store, self.backend = store, backend
        self.world = world or SimWorld.default_room()
        self.dt = 1.0 / rate_hz
        self.ready = threading.Event()
        self.error = None
        self._halt = threading.Event()

    def stop(self) -> None:
        self._halt.set()

    def sense(self) -> dict:
        p = self.backend.pose()
        x, y, yaw = p["x"], p["y"], math.radians(p["yaw_deg"])
        center = min(self.world.raycast(x, y, yaw + a)[0] for a in np.radians([-5, 0, 5]))
        left = np.mean([self.world.raycast(x, y, yaw + a)[0] for a in np.radians([-25, -20, -15])])
        right = np.mean([self.world.raycast(x, y, yaw + a)[0] for a in np.radians([15, 20, 25])])
        lateral = float((right - left) / (right + left)) if right + left > 0 else 0.0
        coll = float(np.clip((2.5 - center) / 1.5, 0.0, 1.0))
        steer = float(np.clip(2.0 * lateral, -1, 1))
        # synthetic 200x200 frame: darker columns = closer surfaces
        cols = np.linspace(-self.FOV / 2, self.FOV / 2, 200)
        d = np.array([self.world.raycast(x, y, yaw + a)[0] for a in cols])
        row = np.clip(255 * (d / 10.0), 20, 235).astype(np.uint8)
        frame = np.tile(row, (200, 1))
        return dict(steer=steer, coll_cnn=coll, depth_mm=center * 1000.0,
                    lateral=lateral if abs(lateral) > 0.05 else 0.0, vertical=0.0,
                    frame=frame, source="sim")

    def describe_view(self) -> str:
        """Ground-truth 'vision' answer used when no VLM is available in sim."""
        p = self.backend.pose()
        x, y, yaw = p["x"], p["y"], math.radians(p["yaw_deg"])
        seen = {}
        for a in np.radians(np.linspace(-36, 36, 25)):
            dist, hit = self.world.raycast(x, y, yaw + a)
            if hit is not None and (hit not in seen or dist < seen[hit][0]):
                seen[hit] = (dist, math.degrees(a))
        if not seen:
            return "Only walls are visible."
        parts = []
        for i, (dist, ang) in sorted(seen.items(), key=lambda kv: kv[1][0]):
            side = "ahead" if abs(ang) < 8 else ("to the right" if ang > 0 else "to the left")
            parts.append(f"{self.world.labels.get(i, 'an obstacle')} about {dist:.1f} m {side}")
        return "I can see " + "; ".join(parts) + "."

    def run(self) -> None:
        self.ready.set()
        while not self._halt.is_set():
            self.store.update(**self.sense())
            self._halt.wait(self.dt)
