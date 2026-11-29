"""
3-D occupancy map (log-odds voxels) built from the OAK depth image + estimated pose.

Used for exploration planning and coverage scoring. (RTAB-Map builds its own map too;
this one is independent so the SAR stack works with every localisation backend.)

    vm = VoxelMap(bounds_min, bounds_max, res=0.2)
    vm.integrate(depth_mm, K, world_T_cam)
    vm.state()  -> int8 array: -1 unknown, 0 free, 1 occupied
"""

from __future__ import annotations

from typing import Optional

import numpy as np

UNKNOWN, FREE, OCC = -1, 0, 1


class VoxelMap:
    def __init__(self, bmin, bmax, res: float = 0.2, max_range: float = 6.0, stride: int = 8):
        self.res = res
        self.bmin = np.asarray(bmin, float)
        self.shape = np.ceil((np.asarray(bmax, float) - self.bmin) / res).astype(int)
        self.L = np.zeros(self.shape, np.float32)          # log-odds
        self.seen = np.zeros(self.shape, bool)
        self.max_range, self.stride = max_range, stride
        self.l_free, self.l_occ, self.l_min, self.l_max = -0.4, 0.85, -2.0, 3.5

    # -- indexing ---------------------------------------------------------------
    def idx(self, pts: np.ndarray) -> np.ndarray:
        return np.floor((pts - self.bmin) / self.res).astype(int)

    def center(self, ijk: np.ndarray) -> np.ndarray:
        return self.bmin + (np.asarray(ijk) + 0.5) * self.res

    def inside(self, ijk: np.ndarray) -> np.ndarray:
        return np.all((ijk >= 0) & (ijk < self.shape), axis=-1)

    def state(self) -> np.ndarray:
        s = np.full(self.shape, UNKNOWN, np.int8)
        s[self.seen & (self.L <= 0)] = FREE
        s[self.seen & (self.L > 0)] = OCC
        return s

    def query(self, p) -> int:
        ijk = self.idx(np.asarray(p, float)[None])[0]
        if not self.inside(ijk[None])[0]:
            return UNKNOWN
        if not self.seen[tuple(ijk)]:
            return UNKNOWN
        return OCC if self.L[tuple(ijk)] > 0 else FREE

    # -- integration ------------------------------------------------------------
    def integrate(self, depth_mm: np.ndarray, K, world_T_cam: np.ndarray,
                  max_range: Optional[float] = None) -> None:
        """depth_mm: uint16 planar depth (0 = invalid); world_T_cam: camera optical frame."""
        rng = max_range or self.max_range
        s = self.stride
        d = depth_mm[s // 2::s, s // 2::s].astype(np.float32) / 1000.0
        h, w = d.shape
        v, u = np.mgrid[0:h, 0:w]
        u = u * s + s // 2
        v = v * s + s // 2
        fx, cx, cy = K[0][0], K[0][2], K[1][2]
        valid = d > 0
        hit = valid & (d < rng)
        z = np.minimum(d, rng)          # beyond range: free up to range, no hit
        # invalid pixels (stereo holes) carry no information and are skipped
        z, u, v, hit = z[valid].ravel(), u[valid].ravel(), v[valid].ravel(), hit[valid].ravel()
        if z.size == 0:
            return
        rays = np.stack([(u - cx) / fx, (v - cy) / fx, np.ones_like(u, float)], -1)   # z = 1
        R, t = world_T_cam[:3, :3], world_T_cam[:3, 3]
        # free space: samples along each ray up to just before the hit
        step = self.res * 0.7
        n = int(rng / step) + 1
        ts = np.arange(1, n) * step                                  # depth values along optical axis
        free_pts = []
        for k in range(0, len(ts), 16):                               # chunk to bound memory
            tt = ts[k:k + 16]
            mask = tt[None, :] < (z[:, None] - self.res)              # stop before the surface
            if not mask.any():
                break
            P = rays[:, None, :] * tt[None, :, None]
            free_pts.append(P[mask])
        if free_pts:
            Pc = np.concatenate(free_pts)
            Pw = Pc @ R.T + t
            ijk = self.idx(Pw)
            ijk = ijk[self.inside(ijk)]
            if len(ijk):
                ijk = np.unique(ijk, axis=0)
                ix = tuple(ijk.T)
                self.L[ix] = np.maximum(self.l_min, self.L[ix] + self.l_free)
                self.seen[ix] = True
        if hit.any():
            Ph = (rays[hit] * z[hit, None]) @ R.T + t
            ijk = self.idx(Ph)
            ijk = ijk[self.inside(ijk)]
            if len(ijk):
                ijk = np.unique(ijk, axis=0)
                ix = tuple(ijk.T)
                self.L[ix] = np.minimum(self.l_max, self.L[ix] + self.l_occ)
                self.seen[ix] = True

    def carve(self, p, radius: float = 0.3) -> None:
        """Space the drone has physically flown through is free (its own body swept it)."""
        r = int(np.ceil(radius / self.res))
        c = self.idx(np.asarray(p, float)[None])[0]
        lo = np.maximum(c - r, 0)
        hi = np.minimum(c + r + 1, self.shape)
        if np.any(lo >= hi):
            return
        sl = tuple(slice(a, b) for a, b in zip(lo, hi))
        self.L[sl] = np.minimum(self.L[sl], self.l_free * 2)
        self.seen[sl] = True

    # -- products ---------------------------------------------------------------
    def slice_image(self, z: float, band: float = 0.4) -> np.ndarray:
        """Top-down image (x right, y up) of the band [z-band, z+band]: 0 unknown, 1 free, 2 occupied."""
        k0 = max(0, int((z - band - self.bmin[2]) / self.res))
        k1 = min(self.shape[2], int((z + band - self.bmin[2]) / self.res) + 1)
        st = self.state()[:, :, k0:k1]
        occ = (st == OCC).any(axis=2)
        free = (st == FREE).any(axis=2)
        img = np.zeros(st.shape[:2], np.uint8)
        img[free] = 1
        img[occ] = 2
        return img
