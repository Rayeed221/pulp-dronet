"""
Exploration planning on the voxel map.

  * traversable = known-free voxels after inflating obstacles AND unknown space
    (the drone never plans through space it has not seen)
  * one breadth-first wavefront from the drone gives the path cost to every reachable
    voxel at once (vectorised with scipy.ndimage, fast enough to replan every few s)
  * frontiers = reachable voxels next to unknown space, clustered; each cluster is a
    candidate goal with an information-gain estimate (its size)
  * a path is read back by descending the wavefront from the goal
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from ..mapping.voxel import FREE, OCC, UNKNOWN, VoxelMap

N6 = ndimage.generate_binary_structure(3, 1)


@dataclass
class Frontier:
    goal: np.ndarray        # world xyz of the reachable voxel to fly to
    centroid: np.ndarray    # world xyz of the frontier cluster
    size: int               # voxels in the cluster (information gain proxy)
    cost: float             # path length to goal (m)
    up: float               # goal z - drone z (m)


class Planner:
    def __init__(self, vm: VoxelMap, inflate_xy: float = 0.4, inflate_z: float = 0.2,
                 z_min: float = 0.4, band=(0.6, 1.9), floor_height: float = 3.0):
        self.vm = vm
        self.band = band                 # allowed height above the surface below (m)
        self.H = floor_height
        r = vm.res
        # inflation in whole voxels (floor): with 0.2 m voxels a 1-voxel ring = 0.2-0.3 m effective
        # clearance, which keeps 1 m doorways open; waypoints are then pushed towards the middle
        # of free space (see _centre) so the drone does not scrape door frames
        ixy, iz = max(1, int(inflate_xy / r + 1e-6)), max(1, int(inflate_z / r + 1e-6))
        yy, xx = np.mgrid[-ixy:ixy + 1, -ixy:ixy + 1]
        disk = (xx ** 2 + yy ** 2) <= ixy ** 2 + 0.5
        self.struct = np.repeat(disk[:, :, None], 2 * iz + 1, axis=2)
        self.z_min_k = int(np.ceil((z_min - vm.bmin[2]) / r))
        self.dist = None
        self.trav = None

    def update(self, start_xyz) -> bool:
        vm = self.vm
        st = vm.state()
        occ = st == OCC
        unknown = st == UNKNOWN
        blocked = ndimage.binary_dilation(occ, structure=self.struct)
        trav = (st == FREE) & ~blocked
        trav[:, :, :self.z_min_k] = False
        # stay at flight height ABOVE WHATEVER IS BELOW (floor, furniture, stair steps):
        # this keeps the drone below door lintels and makes it follow staircases naturally
        self.hab = self._height_above_surface(occ)
        lo, hi = self.band
        in_band = (self.hab >= lo - 1e-6) & (self.hab <= hi)
        unknown_surface = np.isnan(self.hab)
        zrel = np.mod(vm.center(np.zeros(3, int))[2] + np.arange(vm.shape[2]) * vm.res, self.H)
        band_guess = ((zrel >= lo) & (zrel <= hi))[None, None, :]
        trav &= in_band | (unknown_surface & band_guess)
        s = vm.idx(np.asarray(start_xyz, float)[None])[0]
        s = np.clip(s, 0, np.array(vm.shape) - 1)
        if not trav[tuple(s)]:                       # drone inside inflation: free a small bubble
            sl = tuple(slice(max(0, c - 2), c + 3) for c in s)
            trav[sl] |= (st[sl] != OCC)
            if not trav[tuple(s)]:
                trav[tuple(s)] = True
        dist = np.full(vm.shape, -1, np.int32)
        front = np.zeros(vm.shape, bool)
        front[tuple(s)] = True
        reached = front.copy()
        dist[tuple(s)] = 0
        k = 0
        while front.any() and k < 2000:
            k += 1
            nxt = ndimage.binary_dilation(front, structure=N6, mask=trav) & ~reached
            dist[nxt] = k
            reached |= nxt
            front = nxt
        self.dist, self.trav, self.unknown, self.start = dist, trav, unknown, s
        self.clear = ndimage.distance_transform_edt(~occ) * vm.res      # clearance to obstacles (m)
        return True

    def _height_above_surface(self, occ: np.ndarray) -> np.ndarray:
        """Per voxel: distance (m) down to the nearest occupied voxel in its column, NaN if none
        within 3 m (surface not seen yet)."""
        vm = self.vm
        nz = vm.shape[2]
        kidx = np.where(occ, np.arange(nz)[None, None, :], -1)
        last = np.maximum.accumulate(kidx, axis=2)              # index of last occupied at/below
        below = np.concatenate([np.full(occ.shape[:2] + (1,), -1), last[:, :, :-1]], axis=2)
        hab = (np.arange(nz)[None, None, :] - below) * vm.res
        hab = hab.astype(np.float32)
        hab[(below < 0) | (hab > 3.0)] = np.nan
        return hab

    def frontiers(self, min_size: int = 6, min_cost_m: float = 1.2) -> list[Frontier]:
        vm, dist = self.vm, self.dist
        reach = dist * vm.res >= min_cost_m          # frontiers right at the drone are useless
        near_unknown = ndimage.binary_dilation(self.unknown, structure=N6)
        fmask = reach & near_unknown
        fmask[:, :, :self.z_min_k] = False
        lab, n = ndimage.label(fmask, structure=np.ones((3, 3, 3)))
        out = []
        if n == 0:
            return out
        idx = np.argwhere(fmask)
        labs = lab[fmask]
        dvals = dist[fmask]
        sz = np.bincount(labs, minlength=n + 1)
        start_c = vm.center(self.start)
        for li in range(1, n + 1):
            if sz[li] < min_size:
                continue
            m = labs == li
            cells = idx[m]
            dv = dvals[m]
            cen = cells.mean(axis=0)
            # goal: reachable cell of the cluster closest (in path cost) to the drone,
            # biased towards the cluster centre
            score = dv + 0.5 * np.linalg.norm(cells - cen, axis=1)
            g = cells[int(np.argmin(score))]
            out.append(Frontier(goal=vm.center(g), centroid=vm.center(cen), size=int(sz[li]),
                                cost=float(dist[tuple(g)]) * vm.res, up=float(vm.center(g)[2] - start_c[2])))
        return out

    def path_to(self, goal_xyz) -> list[np.ndarray]:
        vm, dist = self.vm, self.dist
        g = vm.idx(np.asarray(goal_xyz, float)[None])[0]
        if not (vm.inside(g[None])[0] and dist[tuple(g)] >= 0):
            return []
        path = [g]
        cur = g
        offs = np.argwhere(N6) - 1
        while dist[tuple(cur)] > 0:
            best = None
            for o in offs:
                nb = cur + o
                if not vm.inside(nb[None])[0]:
                    continue
                dv = dist[tuple(nb)]
                if 0 <= dv < dist[tuple(cur)] and (best is None or dv < dist[tuple(best)]):
                    best = nb
            if best is None:
                break
            cur = best
            path.append(cur)
        rev = list(reversed(path))
        cells = [c if i in (0, len(rev) - 1) else self._centre(c) for i, c in enumerate(rev)]
        pts = [vm.center(c) for c in cells]
        return _shortcut(pts, self)

    def _centre(self, c, r: int = 2):
        """Move a path cell sideways (x/y, same height) to the most open nearby traversable cell."""
        vm = self.vm
        best, bc = c, self.clear[tuple(c)]
        for dx in range(-r, r + 1):
            for dy in range(-r, r + 1):
                n = c + np.array([dx, dy, 0])
                if vm.inside(n[None])[0] and self.trav[tuple(n)] and self.dist[tuple(n)] >= 0:
                    cl = self.clear[tuple(n)] - 0.05 * (abs(dx) + abs(dy))
                    if cl > bc + 0.05:
                        best, bc = n, cl
        return best

    def segment_free(self, a, b, min_clear: float = 0.35) -> bool:
        n = int(np.linalg.norm(b - a) / (self.vm.res * 0.5)) + 1
        for s in np.linspace(0, 1, n):
            ijk = self.vm.idx((a + (b - a) * s)[None])[0]
            if not self.vm.inside(ijk[None])[0] or not self.trav[tuple(ijk)]:
                return False
            if self.clear[tuple(ijk)] < min_clear and 0.0 < s < 1.0:
                return False
        return True


def _shortcut(pts: list, planner: "Planner") -> list:
    """Greedy line-of-sight smoothing so the drone flies straight lines, not grid steps."""
    if len(pts) <= 2:
        return pts
    out = [pts[0]]
    i = 0
    while i < len(pts) - 1:
        j = len(pts) - 1
        while j > i + 1 and not planner.segment_free(pts[i], pts[j]):
            j -= 1
        out.append(pts[j])
        i = j
    return out
