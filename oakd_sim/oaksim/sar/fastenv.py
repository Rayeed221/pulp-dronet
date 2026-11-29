"""
Fast abstract search-and-rescue environment for LEARNING the search strategy.

Rendering + physics run at ~1x real time, far too slow to learn "where to search next"
(that needs thousands of missions). This env keeps exactly the same buildings (same
generator, same ground truth) but abstracts the flying:

  * the map is a 2-D occupancy grid per floor (0.25 m cells) rasterised from the MuJoCo
    model at flight height (0.8-1.6 m above each floor)
  * the drone 'flies' to the chosen frontier along the BFS shortest path; time = length /
    cruise speed + a sweep; on the way and on arrival a 73-deg / 360-deg sensor reveals cells
    by ray casting; victims in view are detected with a probability
  * floors are connected through the stairwell (reaching the stairwell on floor f makes the
    stairwell of floor f+1 reachable at the cost of one flight)

The decision the policy makes is the same one Explorer makes in the full simulator: which
frontier next. Both use `candidate_features()`, so a policy trained here plugs straight into
`python -m oaksim sar --policy <file>`.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from ..world.building import CORR_HALF, STAIR_W, STAIR_X0, STAIR_X1
from ..world.generator import Scenario, build_world

N_FEAT = 10
CELL = 0.25


def candidate_features(sizes, costs, ups, outside, home_d, time_left, floor_frac, H) -> np.ndarray:
    """Scale-free features shared by the fast env and the full simulator.
    sizes/costs/ups/outside/home_d: arrays over candidates; time_left in [0,1]; floor_frac in [0,1]."""
    sizes, costs = np.asarray(sizes, float), np.asarray(costs, float)
    n = len(sizes)
    f = np.zeros((n, N_FEAT), np.float32)
    f[:, 0] = sizes / max(sizes.max(), 1e-6)
    f[:, 1] = costs / max(costs.max(), 1e-6)
    f[:, 2] = np.minimum(costs / 20.0, 2.0)
    f[:, 3] = np.clip(np.asarray(ups, float) / H, -2, 2)
    f[:, 4] = np.asarray(outside, float)
    f[:, 5] = np.minimum(np.asarray(home_d, float) / 20.0, 2.0)
    f[:, 6] = time_left
    f[:, 7] = (np.abs(np.asarray(ups, float)) < H * 0.5).astype(float)
    f[:, 8] = floor_frac
    f[:, 9] = min(n, 20) / 20.0
    return f


@dataclass
class _Floor:
    occ: np.ndarray       # True = obstacle
    known: np.ndarray     # observed cells
    stair: np.ndarray     # stairwell cells


class FastSAR:
    def __init__(self, sc: Scenario, budget_s: float = 600.0, cruise: float = 0.5, seed: int = 0,
                 p_detect: float = 0.8, sensor_range: float = 5.0):
        import mujoco
        self.sc = sc
        self.rng = random.Random(seed)
        xml, info = build_world(sc)
        self.B = info["building"]
        m = mujoco.MjModel.from_xml_string(xml)
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        self.H, self.nf = self.B["floor_height"], self.B["floors"]
        L, W = self.B["length"], self.B["width"]
        self.x0, self.y0 = -3.0, -W / 2 - 0.5
        self.nx, self.ny = int((L + 3.5) / CELL), int((W + 1.0) / CELL)
        self.floors = [self._raster(m, d, f) for f in range(self.nf)]
        self.budget, self.cruise = budget_s, cruise
        self.p_detect, self.range = p_detect, sensor_range
        self.victims = [dict(v) for v in self.B["victims"]]
        self.home = (0, self._cell(-2.5, 0.0))
        self.reset()

    # ------------------------------------------------------------------ geometry
    def _cell(self, x, y):
        return (int((x - self.x0) / CELL), int((y - self.y0) / CELL))

    def _raster(self, m, d, f) -> _Floor:
        import mujoco
        occ = np.zeros((self.nx, self.ny), bool)
        z0, z1 = f * self.H + 0.7, f * self.H + 1.7
        for g in range(m.ngeom):
            if m.geom_bodyid[g] != 0:                  # skip the drone
                continue
            name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
            if name == "floor" or name.startswith("victim"):
                continue
            R = d.geom_xmat[g].reshape(3, 3)
            hs = m.geom_size[g]
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
                ext = np.abs(R) @ hs
            else:
                r = hs[0]
                ext = np.array([r, r, hs[1] if m.geom_type[g] in (mujoco.mjtGeom.mjGEOM_CYLINDER,
                                                                  mujoco.mjtGeom.mjGEOM_CAPSULE) else r])
            c = d.geom_xpos[g]
            if c[2] + ext[2] < z0 or c[2] - ext[2] > z1:
                continue
            i0, j0 = self._cell(c[0] - ext[0], c[1] - ext[1])
            i1, j1 = self._cell(c[0] + ext[0], c[1] + ext[1])
            occ[max(0, i0):max(0, i1 + 1), max(0, j0):max(0, j1 + 1)] = True
        stair = np.zeros_like(occ)
        a0, b0 = self._cell(STAIR_X0, CORR_HALF)
        a1, b1 = self._cell(STAIR_X1, CORR_HALF + STAIR_W)
        stair[a0:a1, b0:b1] = True
        if f < self.nf - 1 or f > 0:
            occ[stair] = False                          # flights/landings are flyable along the shaft
        return _Floor(occ, np.zeros_like(occ), stair)

    # ------------------------------------------------------------------ episode
    def reset(self):
        for F in self.floors:
            F.known[:] = False
        self.floor, self.pos = self.home
        self.t = 0.0
        self.found = set()
        self.reached_floor = {0}
        self.stair_reached = set()
        self._sense(full=True)
        return self.candidates()

    def _sense(self, full=False, heading=0.0):
        F = self.floors[self.floor]
        n_rays = 120 if full else 40
        fov = 2 * math.pi if full else math.radians(73)
        steps = int(self.range / (CELL * 0.7))
        i0, j0 = self.pos
        for k in range(n_rays):
            a = heading - fov / 2 + fov * (k + 0.5) / n_rays
            ca, sa = math.cos(a), math.sin(a)
            for s in range(1, steps):
                i = int(i0 + 0.5 + ca * s * 0.7)
                j = int(j0 + 0.5 + sa * s * 0.7)
                if not (0 <= i < self.nx and 0 <= j < self.ny):
                    break
                F.known[i, j] = True
                if F.occ[i, j]:
                    break
        for v in self.victims:
            if v["id"] in self.found or v["floor"] != self.floor:
                continue
            ci, cj = self._cell(v["pos"][0], v["pos"][1])
            dist = math.hypot(ci - i0, cj - j0) * CELL
            if 0 <= ci < self.nx and 0 <= cj < self.ny and F.known[ci, cj] and dist < self.range * 0.9:
                if self.rng.random() < self.p_detect:
                    self.found.add(v["id"])

    def _bfs(self, F):
        free = F.known & ~F.occ
        free = free & ~ndimage.binary_dilation(F.occ & F.known, iterations=1)
        free[self.pos] = True
        dist = np.full(free.shape, -1, np.int32)
        front = np.zeros_like(free)
        front[self.pos] = True
        reached = front.copy()
        dist[self.pos] = 0
        k = 0
        st = ndimage.generate_binary_structure(2, 1)
        while front.any() and k < 600:
            k += 1
            nxt = ndimage.binary_dilation(front, structure=st, mask=free) & ~reached
            dist[nxt] = k
            reached |= nxt
            front = nxt
        return dist

    def candidates(self):
        """Frontier candidates on the current floor + 'take the stairs' options."""
        F = self.floors[self.floor]
        dist = self._bfs(F)
        self._dist = dist
        unknown = ~F.known
        fmask = (dist >= 3) & ndimage.binary_dilation(unknown)
        lab, n = ndimage.label(fmask, structure=np.ones((3, 3)))
        cands = []
        for li in range(1, n + 1):
            cells = np.argwhere(lab == li)
            if len(cells) < 4:
                continue
            dv = dist[tuple(cells.T)]
            g = tuple(cells[int(np.argmin(dv))])
            cands.append({"floor": self.floor, "cell": g, "size": len(cells) * CELL ** 2,
                          "cost": float(dist[g]) * CELL, "up": 0.0})
        # stairs: if the stairwell on this floor is reachable, offer the floors above/below
        sc = np.argwhere(F.stair & (dist >= 0))
        if len(sc):
            g = tuple(sc[int(np.argmin(dist[tuple(sc.T)]))])
            for nf in (self.floor + 1, self.floor - 1):
                if 0 <= nf < self.nf:
                    unk = 1.0 - self.floors[nf].known.mean()
                    cands.append({"floor": nf, "cell": g, "size": unk * self.nx * self.ny * CELL ** 2 * 0.3,
                                  "cost": float(dist[g]) * CELL + 8.0, "up": (nf - self.floor) * self.H})
        self.cands = cands
        return cands

    def features(self) -> np.ndarray:
        c = self.cands
        if not c:
            return np.zeros((0, N_FEAT), np.float32)
        hx, hy = self.home[1]
        home_d = [math.hypot(x["cell"][0] - hx, x["cell"][1] - hy) * CELL + abs(x["floor"]) * 8 for x in c]
        F = self.floors[self.floor]
        inside = ~F.occ
        frac = float(F.known[inside].mean())
        return candidate_features([x["size"] for x in c], [x["cost"] for x in c], [x["up"] for x in c],
                                  [0.0] * len(c), home_d, max(0.0, 1 - self.t / self.budget), frac, self.H)

    def coverage(self) -> float:
        k = sum(int((F.known & ~F.occ).sum()) for F in self.floors)
        tot = sum(int((~F.occ).sum()) for F in self.floors)
        return k / max(tot, 1)

    def step(self, idx: int):
        c = self.cands[idx]
        cov0, found0 = self.coverage(), len(self.found)
        # fly along the BFS path, sensing forward every ~1 m
        path = self._path(c["cell"])
        for k in range(0, len(path), 4):
            p = path[k]
            if k + 4 < len(path):
                q = path[k + 4]
                head = math.atan2(q[1] - p[1], q[0] - p[0])
                self.pos = p
                self._sense(full=False, heading=head)
        self.pos = c["cell"]
        self.t += c["cost"] / self.cruise + 6.0
        if c["floor"] != self.floor:
            self.floor = c["floor"]
            self.reached_floor.add(self.floor)
        self._sense(full=True)
        rew = 60.0 * (self.coverage() - cov0) + 10.0 * (len(self.found) - found0) - 0.01 * (c["cost"] / self.cruise + 6)
        hx, hy = self.home[1]
        ret = (math.hypot(self.pos[0] - hx, self.pos[1] - hy) * CELL + self.floor * 10) / self.cruise
        done = self.t + ret > self.budget
        cands = self.candidates() if not done else []
        if not done and not cands:
            done = True
        return cands, rew, done

    def _path(self, goal):
        dist = self._dist
        if dist[goal] < 0:
            return [goal]
        cur, path = goal, [goal]
        while dist[cur] > 0:
            i, j = cur
            best = None
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                n = (i + di, j + dj)
                if 0 <= n[0] < self.nx and 0 <= n[1] < self.ny and 0 <= dist[n] < dist[cur]:
                    best = n
                    break
            if best is None:
                break
            cur = best
            path.append(cur)
        return path[::-1]


def classic_choice(feats: np.ndarray) -> int:
    """The ClassicSAR rule expressed on the shared features (for comparison/imitation)."""
    s = np.sqrt(feats[:, 0] + 1e-6) / (1.0 + 10 * feats[:, 2])
    s = s * np.where(feats[:, 7] > 0.5, 1.0, np.where(feats[:, 8] > 0.85, 4.0 * 0.15, 0.15))
    return int(np.argmax(s))
