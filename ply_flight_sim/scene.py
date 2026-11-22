"""
Scene = static point cloud loaded from a .ply  +  obstacles inserted at run time.

Provides
  * clearance(p)   -> distance from p to the nearest scene/obstacle point
                      (ground-truth collision check, never shown to the planner)
  * render(...)    -> RGB + metric depth image from the drone's onboard camera
                      (this is all the planner gets to see)
"""

from __future__ import annotations

import numpy as np
import cv2
from scipy.spatial import cKDTree

from ply_io import load_ply
from obstacles import make_obstacle, SPACING

CHUNK = 3.0  # metres, spatial chunk used for fast frustum culling


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def voxel_downsample(pts, cols, voxel):
    key = np.floor(pts / voxel).astype(np.int64)
    key -= key.min(0)
    dims = key.max(0) + 1
    flat = (key[:, 0] * dims[1] + key[:, 1]) * dims[2] + key[:, 2]
    uniq, inv = np.unique(flat, return_inverse=True)
    cnt = np.bincount(inv).astype(np.float64)
    out_p = np.stack([np.bincount(inv, pts[:, k].astype(np.float64)) / cnt for k in range(3)], 1)
    out_c = np.stack([np.bincount(inv, cols[:, k].astype(np.float64)) / cnt for k in range(3)], 1)
    return out_p.astype(np.float32), out_c.astype(np.uint8)


def height_colors(pts):
    z = pts[:, 2]
    t = np.clip((z - z.min()) / max(np.ptp(z), 1e-6), 0, 1)
    c = cv2.applyColorMap((t * 255).astype(np.uint8).reshape(-1, 1), cv2.COLORMAP_VIRIDIS)
    return c.reshape(-1, 3)[:, ::-1].copy()


def orient_up(pts, up):
    """Rotate so that the requested axis becomes +Z (simulator is Z-up)."""
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    if up == "z":
        return pts
    if up == "y":      # Y-up (OpenGL / Blender-glTF style)
        return np.stack([x, -z, y], 1)
    if up == "-y":     # Y-down (COLMAP / OpenCV style)
        return np.stack([x, z, -y], 1)
    if up == "-z":
        return np.stack([x, -y, -z], 1)
    raise ValueError(f"bad --up-axis {up}")


def camera_basis(yaw, pitch):
    cy, sy, cp, sp = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
    fwd = np.array([cy * cp, sy * cp, sp])
    right = np.array([sy, -cy, 0.0])
    down = -np.cross(right, fwd)
    return right, down, fwd


class Scene:
    def __init__(self, ply_path, up_axis="z", scale=1.0, voxel=0.05,
                 max_points=1_500_000, recenter=True, mesh_spacing=0.03):
        pts, cols = load_ply(ply_path, mesh_spacing=mesh_spacing / max(scale, 1e-9))
        pts = orient_up(pts.astype(np.float64), up_axis) * scale
        if recenter:  # XY centred on origin, lowest point at z=0
            lo, hi = pts.min(0), pts.max(0)
            pts -= np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
        if cols is None:
            cols = height_colors(pts)
        self.n_raw = len(pts)

        while True:
            p, c = voxel_downsample(pts, cols, voxel)
            if len(p) <= max_points:
                break
            voxel *= 1.25
        self.voxel = voxel
        self.tree = cKDTree(p)
        # splat footprint: use measured point spacing, not just the voxel size
        sample = p[np.random.default_rng(0).choice(len(p), min(len(p), 4000), replace=False)]
        d, _ = self.tree.query(sample, k=2)
        self.spacing = float(max(voxel, np.median(d[:, 1]) * 1.6))

        # chunk-sort for frustum culling
        ck = np.floor(p / CHUNK).astype(np.int64)
        ck -= ck.min(0)
        dims = ck.max(0) + 1
        flat = (ck[:, 0] * dims[1] + ck[:, 1]) * dims[2] + ck[:, 2]
        order = np.argsort(flat, kind="stable")
        self.pts, self.cols = p[order], c[order]
        flat = flat[order]
        uniq, start = np.unique(flat, return_index=True)
        self.c_start = start
        self.c_end = np.append(start[1:], len(flat))
        self.c_center = np.stack([self.pts[s:e].mean(0) for s, e in zip(self.c_start, self.c_end)])
        self.c_rad = np.array([np.linalg.norm(self.pts[s:e] - cc, axis=1).max()
                               for s, e, cc in zip(self.c_start, self.c_end, self.c_center)]) + 0.1

        self.bmin, self.bmax = self.pts.min(0), self.pts.max(0)
        self.obstacles = []          # list of dicts
        self._obs_pts = np.zeros((0, 3), np.float32)
        self._obs_cols = np.zeros((0, 3), np.uint8)
        self._obs_tree = None
        self._next_id = 1

    # ------------------------------------------------------------------ #
    # obstacles
    # ------------------------------------------------------------------ #
    def ground_z(self, x, y, below, r=0.3):
        """Highest static point under (x, y) and below height ``below`` (None if none)."""
        m = (np.abs(self.pts[:, 0] - x) < r) & (np.abs(self.pts[:, 1] - y) < r) & (self.pts[:, 2] < below)
        return float(self.pts[m, 2].max()) if m.any() else None

    def add_obstacle(self, kind, center, yaw=0.0, size=1.0, ply_path=None, ground=None):
        """center=(x,y,z).  If ``ground`` is given the model is shifted so its lowest point sits there."""
        p, c = make_obstacle(kind, size=size, ply_path=ply_path)
        cy, sy = np.cos(yaw), np.sin(yaw)
        R = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], np.float32)
        p = p @ R.T
        if ground is not None:
            p = p + np.array([center[0], center[1], ground - p[:, 2].min()], np.float32)
        else:
            p = p + np.asarray(center, np.float32)
        center = p.mean(0)
        ob = {"id": self._next_id, "kind": kind, "center": np.asarray(center, float),
              "pts": p, "cols": c, "radius": float(np.linalg.norm(p - p.mean(0), axis=1).max())}
        self._next_id += 1
        self.obstacles.append(ob)
        self._rebuild_obstacles()
        return ob

    def remove_last_obstacle(self):
        if self.obstacles:
            self.obstacles.pop()
            self._rebuild_obstacles()

    def clear_obstacles(self):
        self.obstacles.clear()
        self._rebuild_obstacles()

    def _rebuild_obstacles(self):
        if self.obstacles:
            self._obs_pts = np.concatenate([o["pts"] for o in self.obstacles])
            self._obs_cols = np.concatenate([o["cols"] for o in self.obstacles])
            self._obs_tree = cKDTree(self._obs_pts)
        else:
            self._obs_pts = np.zeros((0, 3), np.float32)
            self._obs_cols = np.zeros((0, 3), np.uint8)
            self._obs_tree = None

    # ------------------------------------------------------------------ #
    # ground-truth proximity (used only for collision detection / metrics)
    # ------------------------------------------------------------------ #
    def clearance(self, p):
        return self.nearest(p)[0]

    def nearest(self, p):
        """(distance, unit vector pointing from the nearest scene point toward p)."""
        p = np.asarray(p, float)
        d, i = self.tree.query(p)
        q = self.tree.data[i]
        if self._obs_tree is not None:
            d2, i2 = self._obs_tree.query(p)
            if d2 < d:
                d, q = d2, self._obs_tree.data[i2]
        n = p - q
        nn = np.linalg.norm(n)
        return float(d), (n / nn if nn > 1e-9 else np.array([0.0, 0.0, 1.0]))

    # ------------------------------------------------------------------ #
    # rendering
    # ------------------------------------------------------------------ #
    def _visible_static(self, pos, right, down, fwd, hfov, vfov, far):
        rel = self.c_center - pos
        x, y, z = rel @ right, rel @ down, rel @ fwd
        r = self.c_rad
        tx, ty = np.tan(hfov / 2) * 1.05, np.tan(vfov / 2) * 1.05
        ok = ((z > -r) & (np.sqrt(x * x + y * y + z * z) < far + r)
              & (np.abs(x) < tx * np.maximum(z, 0) + 1.5 * r)
              & (np.abs(y) < ty * np.maximum(z, 0) + 1.5 * r))
        sel = np.nonzero(ok)[0]
        if len(sel) == 0:
            return self.pts[:0], self.cols[:0]
        idx = np.concatenate([np.arange(self.c_start[i], self.c_end[i]) for i in sel])
        return self.pts[idx], self.cols[idx]

    def render(self, pos, yaw, pitch=0.0, width=320, height=240, hfov_deg=73.0,
               near=0.25, far=12.0):
        """Returns (rgb[H,W,3] uint8 BGR-order-agnostic RGB, depth[H,W] float32, inf = no return)."""
        hfov = np.deg2rad(hfov_deg)
        f = (width / 2) / np.tan(hfov / 2)
        vfov = 2 * np.arctan((height / 2) / f)
        right, down, fwd = camera_basis(yaw, pitch)
        R = np.stack([right, down, fwd])
        pos = np.asarray(pos, float)

        zbuf = np.full(height * width, np.inf, np.float32)
        cbuf = np.zeros((height * width, 3), np.uint8)
        cbuf[:] = (25, 25, 30)

        sp, sc = self._visible_static(pos, right, down, fwd, hfov, vfov, far)
        layers = [(sp, sc, self.spacing)]
        if len(self._obs_pts):
            layers.append((self._obs_pts, self._obs_cols, SPACING * 1.6))
        for p, c, spacing in layers:
            if len(p) == 0:
                continue
            pc = (p - pos.astype(np.float32)) @ R.T.astype(np.float32)
            z = pc[:, 2]
            m = (z > near) & (z < far)
            pc, z, c = pc[m], z[m], c[m]
            u = np.round(pc[:, 0] / z * f + (width - 1) / 2).astype(np.int32)
            v = np.round(pc[:, 1] / z * f + (height - 1) / 2).astype(np.int32)
            size = np.clip(np.ceil(f * spacing / z), 1, 9).astype(np.int32)
            order = np.argsort(-z)                         # far -> near
            u, v, z, c, size = u[order], v[order], z[order], c[order], size[order]
            for s in np.unique(size):
                g = size == s
                ug, vg, zg, cg = u[g], v[g], z[g], c[g]
                lo = -(int(s) // 2)
                for dv in range(lo, lo + int(s)):
                    for du in range(lo, lo + int(s)):
                        uu, vv = ug + du, vg + dv
                        ok = (uu >= 0) & (uu < width) & (vv >= 0) & (vv < height)
                        idx = vv[ok] * width + uu[ok]
                        zz = zg[ok]
                        win = zz < zbuf[idx]
                        idx, zz = idx[win], zz[win]
                        zbuf[idx] = zz
                        cbuf[idx] = cg[ok][win]

        depth = zbuf.reshape(height, width)
        rgb = cbuf.reshape(height, width, 3)
        depth, rgb = _fill_pinholes(depth, rgb)
        # mild distance fog so depth is readable in the RGB view
        fog = np.clip(1.0 - 0.55 * np.where(np.isfinite(depth), depth, far) / far, 0.3, 1.0)
        rgb = (rgb * fog[..., None]).astype(np.uint8)
        return rgb, depth


def _fill_pinholes(depth, rgb):
    """Fill empty pixels that are mostly surrounded by hits (sampling gaps)."""
    H, W = depth.shape
    pad = np.pad(depth, 1, constant_values=np.inf)
    padc = np.pad(rgb, ((1, 1), (1, 1), (0, 0)))
    stack = np.stack([pad[1 + dy:1 + dy + H, 1 + dx:1 + dx + W]
                      for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dy, dx) != (0, 0)])
    offs = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dy, dx) != (0, 0)]
    finite = np.isfinite(stack).sum(0)
    arg = stack.argmin(0)
    best = stack.min(0)
    hole = (~np.isfinite(depth)) & (finite >= 5)
    out_d, out_c = depth.copy(), rgb.copy()
    out_d[hole] = best[hole]
    ys, xs = np.nonzero(hole)
    for k, (dy, dx) in enumerate(offs):
        sel = arg[ys, xs] == k
        out_c[ys[sel], xs[sel]] = padc[1 + ys[sel] + dy, 1 + xs[sel] + dx]
    return out_d, out_c
