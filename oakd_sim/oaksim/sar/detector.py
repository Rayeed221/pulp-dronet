"""
Victim detection.

OracleDetector - a stand-in for a trained person detector (YOLO on the OAK RGB/mono
image). It uses ground truth only to decide *whether* a victim is visible in the
left camera (in frustum, not occluded per the rendered depth, within range, lit),
then behaves like a real detector: per-frame miss probability, worse in the dark,
and the reported 3-D position is computed from the pixel + measured (emulated)
stereo depth + the ESTIMATED camera pose, so VIO drift shows up in the victim
positions exactly as it would on the real drone.

The interface (update(...) -> list of detections) is what a real ONNX/YOLO detector
plugs into later; `export_boxes()` yields 2-D boxes for building a training set.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np


@dataclass
class Track:
    vid: int                          # internal track id (not GT id)
    hits: int = 0
    positions: list = field(default_factory=list)
    first_t: float = 0.0
    confirmed_t: float = -1.0
    gt_ids: list = field(default_factory=list)   # for scoring only

    @property
    def pos(self) -> np.ndarray:
        return np.median(np.array(self.positions), axis=0)

    @property
    def confirmed(self) -> bool:
        return self.confirmed_t >= 0


class OracleDetector:
    def __init__(self, core, max_range: float = 6.0, p_detect: float = 0.7,
                 confirm_hits: int = 3, seed: int = 0):
        self.core = core
        m = core.model
        self.rng = np.random.default_rng(seed)
        self.max_range, self.p_detect, self.confirm_hits = max_range, p_detect, confirm_hits
        self.parts: dict[int, list[int]] = {}
        for g in range(m.ngeom):
            n = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
            if n.startswith("victim"):
                vid = int(n[6:].split("_")[0])
                self.parts.setdefault(vid, []).append(g)
        self.cam_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "cam_left")
        self.tracks: list[Track] = []
        self.boxes: list = []

    def gt_cam(self) -> np.ndarray:
        """World T optical camera (x right, y down, z forward) from MuJoCo."""
        d = self.core.data
        R = d.cam_xmat[self.cam_id].reshape(3, 3)
        Ro = np.column_stack([R[:, 0], -R[:, 1], -R[:, 2]])
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = Ro, d.cam_xpos[self.cam_id]
        return T

    def update(self, t: float, left: np.ndarray, gt_depth: np.ndarray, depth_mm: np.ndarray,
               K, est_world_T_cam: np.ndarray) -> list[dict]:
        if not self.parts:
            return []
        d = self.core.data
        Tgt = self.gt_cam()
        Rinv, tc = Tgt[:3, :3].T, Tgt[:3, 3]
        fx, cx, cy = K[0][0], K[0][2], K[1][2]
        H, W = gt_depth.shape
        out = []
        for vid, geoms in self.parts.items():
            vis_px = []
            for g in geoms:
                pc = Rinv @ (d.geom_xpos[g] - tc)
                if pc[2] < 0.2 or pc[2] > self.max_range:
                    continue
                u, v = fx * pc[0] / pc[2] + cx, fx * pc[1] / pc[2] + cy
                if not (2 <= u < W - 2 and 2 <= v < H - 2):
                    continue
                if abs(gt_depth[int(v), int(u)] - pc[2]) < 0.3:      # not occluded
                    vis_px.append((u, v, pc[2]))
            if not vis_px:
                continue
            u, v, z = np.mean(vis_px, axis=0)
            light = float(left[max(0, int(v) - 10):int(v) + 10, max(0, int(u) - 10):int(u) + 10].mean())
            p = self.p_detect * (0.35 if light < 25 else 1.0) * min(1.0, 1.4 * len(vis_px) / len(geoms) + 0.3)
            p *= 1.0 if z < 4.5 else 0.6
            if self.rng.random() > p:
                continue
            # measured position: pixel + stereo depth (if valid) + ESTIMATED camera pose
            dm = depth_mm[int(v), int(u)] / 1000.0
            zm = dm if dm > 0 else z + self.rng.normal(0, 0.15)
            pc_m = np.array([(u - cx) / fx * zm, (v - cy) / fx * zm, zm])
            pw = est_world_T_cam[:3, :3] @ pc_m + est_world_T_cam[:3, 3]
            pw += self.rng.normal(0, 0.05, 3)
            self.boxes.append((t, vid, u, v))
            out.append({"t": t, "gt": vid, "pos": pw, "pixel": (u, v), "range": z})
        self._associate(out, t)
        return out

    def _associate(self, dets: list, t: float) -> None:
        for det in dets:
            best, bd = None, 0.8
            for tr in self.tracks:
                dd = float(np.linalg.norm(tr.pos - det["pos"]))
                if dd < bd:
                    best, bd = tr, dd
            if best is None:
                best = Track(len(self.tracks), first_t=t)
                self.tracks.append(best)
            best.hits += 1
            best.positions.append(det["pos"])
            best.gt_ids.append(det["gt"])
            if not best.confirmed and best.hits >= self.confirm_hits:
                best.confirmed_t = t

    def candidates(self) -> list[Track]:
        """Seen but not yet confirmed - worth a closer look."""
        return [tr for tr in self.tracks if not tr.confirmed and tr.hits >= 1]

    def confirmed(self) -> list[Track]:
        return [tr for tr in self.tracks if tr.confirmed]
