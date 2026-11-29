"""
Search-and-rescue explorer (classical, frontier based) - the baseline and teacher.

States: SCAN -> PLAN -> GO -> (SWEEP) -> PLAN ... with INVESTIGATE when the
detector reports a possible victim, RETURN when the time budget runs low or the
building is fully explored, then LAND.

SAR technique encoded in SearchPolicy (swap in a learned one later):
  * primary search: finish the current floor before taking the stairs
  * prefer big unknown regions that are cheap to reach
  * investigate every possible victim from ~1.5 m until confirmed (two-view rule)
  * keep a return reserve: start heading home with time to spare
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

from ..frames import wrap_pi
from .planner import Frontier, Planner


class SearchPolicy:
    name = "base"

    def choose(self, frontiers: list[Frontier], ctx: dict) -> Optional[Frontier]:
        raise NotImplementedError


class ClassicSAR(SearchPolicy):
    """Information gain / cost with a 'finish this floor first' rule."""
    name = "classic"

    def __init__(self, floor_height: float = 3.0, other_floor_factor: float = 0.15):
        self.H = floor_height
        self.other = other_floor_factor

    def choose(self, frontiers, ctx):
        if not frontiers:
            return None
        best, bs = None, -1.0
        area = ctx.get("search_area")              # (xmin, ymin, xmax, ymax) - the building outline
        for f in frontiers:
            s = math.sqrt(f.size) / (1.0 + f.cost)
            if area is not None:
                x, y = f.centroid[0], f.centroid[1]
                if not (area[0] - 0.3 <= x <= area[2] + 0.3 and area[1] - 0.3 <= y <= area[3] + 0.3):
                    s *= 0.03                      # don't waste battery exploring outside
            if abs(f.up) > self.H * 0.5:
                s *= self.other
            if f.goal[2] > ctx.get("z", 0) + 0.3 and ctx.get("floor_done"):
                s *= 4.0                       # current floor done: take the stairs up
            if s > bs:
                best, bs = f, s
        return best


class Explorer:
    def __init__(self, planner: Planner, policy: SearchPolicy, home: np.ndarray,
                 cruise: float = 0.5, climb: float = 0.35, mission_s: float = 360.0,
                 log=print, search_area=None):
        self.pl, self.policy, self.home = planner, policy, np.asarray(home, float)
        self.cruise, self.climb, self.mission_s = cruise, climb, mission_s
        self.search_area = search_area
        self.log = log
        self.state = "SCAN"
        self.yaw_targets: list[float] = []
        self.path: list[np.ndarray] = []
        self.goal: Optional[np.ndarray] = None
        self.blacklist: list[np.ndarray] = []
        self.investigated: set[int] = set()
        self.invest_track = None
        self.t_state = 0.0
        self.progress = (None, 0.0)
        self.replan_at = 0.0
        self.no_frontier = 0
        self.events: list[str] = []
        self._scan_init = False
        self.debug = False

    # ------------------------------------------------------------------ helpers
    def _say(self, t, msg):
        self.events.append(f"{t:6.1f}s {msg}")
        self.log(f"[sar {t:6.1f}s] {msg}")

    def _set(self, st, t):
        if self.debug and st != self.state:
            self.log(f"[sar {t:6.1f}s] {self.state} -> {st}  goal={None if self.goal is None else np.round(self.goal, 1)} path={len(self.path)}")
        self.state, self.t_state = st, t

    def _sweep(self, yaw, full=False):
        if full:
            self.yaw_targets = [wrap_pi(yaw + k * math.pi / 2) for k in (1, 2, 3, 4)]
        else:
            self.yaw_targets = [wrap_pi(yaw + 1.1), wrap_pi(yaw - 1.1)]

    @staticmethod
    def _yaw(T):
        return math.atan2(T[1, 0], T[0, 0])

    def _cmd_towards(self, T, wp, speed_h, face=None):
        p = T[:3, 3]
        yaw = self._yaw(T)
        e = wp - p
        dh = math.hypot(e[0], e[1])
        want = math.atan2(e[1], e[0]) if dh > 0.25 else (face if face is not None else yaw)
        ey = wrap_pi(want - yaw)
        yr = float(np.clip(1.5 * ey, -0.8, 0.8))
        if abs(ey) > 0.35 and dh > 0.25:          # face the direction of travel first (camera)
            vw = np.array([0.0, 0.0, float(np.clip(e[2], -self.climb, self.climb))])
        else:
            n = np.linalg.norm(e)
            v = e / max(n, 1e-6) * min(speed_h, 1.2 * n)
            v[2] = float(np.clip(v[2], -self.climb, self.climb))
            vw = v
        c, s = math.cos(yaw), math.sin(yaw)
        vbx, vby = c * vw[0] + s * vw[1], -s * vw[0] + c * vw[1]
        return (vbx, -vby, -vw[2], -yr)                   # FRD + NED yaw rate

    # ------------------------------------------------------------------ main
    def step(self, t: float, T: np.ndarray, depth_ahead_m: Optional[float], detector,
             floor_done: bool = False) -> tuple:
        """Returns a body FRD velocity command (vx, vy, vz, yaw_rate)."""
        p, yaw = T[:3, 3], self._yaw(T)

        # time to go home?
        if self.state not in ("RETURN", "LAND", "DONE") and t > self.mission_s - self._return_time(p):
            self._say(t, "time budget reached - returning home")
            self._go_home(t, p)

        # possible victim -> investigate
        if self.state in ("GO", "PLAN", "SCAN") and detector is not None:
            for tr in detector.candidates():
                if tr.vid not in self.investigated:
                    self.investigated.add(tr.vid)
                    goal = self._viewpoint(tr.pos, p)
                    if goal is not None:
                        self.invest_track = tr
                        self.path = self.pl.path_to(goal)
                        if self.path:
                            self._say(t, f"possible victim at {np.round(tr.pos, 1)} - investigating")
                            self._set("INVESTIGATE", t)
                            break

        if self.state == "SCAN":
            if not self._scan_init:
                self._sweep(yaw, full=True)
                self._scan_init = True
            return self._do_yaw_targets(t, yaw, next_state="PLAN")

        if self.state == "SWEEP":
            return self._do_yaw_targets(t, yaw, next_state="PLAN")

        if self.state == "PLAN":
            self.pl.update(p)
            fr = [f for f in self.pl.frontiers()
                  if all(np.linalg.norm(f.goal - b) > 0.6 for b in self.blacklist)]
            ff = self._floor_frac(p)
            choice = self.policy.choose(fr, {"z": p[2], "floor_done": floor_done or ff > 0.85, "t": t,
                                             "search_area": self.search_area, "floor_frac": ff})
            if choice is None:
                self.no_frontier += 1
                if self.no_frontier >= 2:
                    self._say(t, "no reachable frontiers left - exploration complete")
                    self._go_home(t, p)
                    return (0.0, 0.0, 0.0, 0.0)
                self._sweep(yaw, full=True)
                self._set("SWEEP", t)
                return (0.0, 0.0, 0.0, 0.0)
            self.no_frontier = 0
            self.goal = choice.goal
            self.path = self.pl.path_to(choice.goal)
            if not self.path:
                self.blacklist.append(choice.goal)
                return (0.0, 0.0, 0.0, 0.0)
            self.progress = (p.copy(), t)
            self._set("GO", t)
            return (0.0, 0.0, 0.0, 0.0)

        if self.state in ("GO", "INVESTIGATE", "RETURN"):
            # reflex: something right in front of the camera -> stop and replan
            if depth_ahead_m is not None and 0 < depth_ahead_m < 0.55 and self.path:
                nxt = self.path[0] if len(self.path) else p
                ahead = math.cos(math.atan2(nxt[1] - p[1], nxt[0] - p[0]) - yaw) > 0.7
                if ahead and math.hypot(nxt[0] - p[0], nxt[1] - p[1]) > 0.3:
                    if self.goal is not None and self.state == "GO":
                        self.blacklist.append(self.goal)
                    self._say(t, f"obstacle {depth_ahead_m:.2f} m ahead - replanning")
                    self._replan_after_block(t, p)
                    return (-0.15, 0.0, 0.0, 0.0)
            while self.path and np.linalg.norm(self.path[0] - p) < 0.35:
                self.path.pop(0)
            if not self.path:
                return self._arrived(t, T)
            # stuck?
            p0, t0 = self.progress
            if t - t0 > 8.0:
                if np.linalg.norm(p - p0) < 0.3:
                    self._say(t, "no progress - abandoning goal")
                    if self.goal is not None:
                        self.blacklist.append(self.goal)
                    self._replan_after_block(t, p)
                    return (0.0, 0.0, 0.0, 0.0)
                self.progress = (p.copy(), t)
            if self.state == "INVESTIGATE" and t - self.t_state > 30:
                self._say(t, "investigation timeout")
                self._set("PLAN", t)
                return (0.0, 0.0, 0.0, 0.0)
            return self._cmd_towards(T, self.path[0], self.cruise)

        if self.state == "LAND":
            return (0.0, 0.0, 0.0, 0.0)
        return (0.0, 0.0, 0.0, 0.0)

    # ------------------------------------------------------------------ sub-steps
    def _do_yaw_targets(self, t, yaw, next_state):
        if not self.yaw_targets:
            self._set(next_state, t)
            return (0.0, 0.0, 0.0, 0.0)
        e = wrap_pi(self.yaw_targets[0] - yaw)
        if abs(e) < 0.12:
            self.yaw_targets.pop(0)
        return (0.0, 0.0, 0.0, -float(np.clip(1.2 * e, -0.7, 0.7)))

    def _arrived(self, t, T):
        p, yaw = T[:3, 3], self._yaw(T)
        if self.state == "INVESTIGATE":
            tr = self.invest_track
            want = math.atan2(tr.pos[1] - p[1], tr.pos[0] - p[0])
            e = wrap_pi(want - yaw)
            if abs(e) > 0.15:
                return (0.0, 0.0, 0.0, -float(np.clip(1.2 * e, -0.7, 0.7)))
            if tr.confirmed or t - self.t_state > 12:
                self._say(t, "victim CONFIRMED" if tr.confirmed else "could not confirm victim")
                self._set("PLAN", t)
            return (0.0, 0.0, 0.0, 0.0)
        if self.state == "RETURN":
            self._say(t, "home reached - landing")
            self._set("LAND", t)
            return (0.0, 0.0, 0.0, 0.0)
        self._sweep(yaw)
        self._set("SWEEP", t)
        return (0.0, 0.0, 0.0, 0.0)

    def _replan_after_block(self, t, p):
        if self.state == "RETURN":
            self.pl.update(p)
            self.path = self.pl.path_to(self._home_goal())
            return
        self._set("PLAN", t)

    def _viewpoint(self, target, p):
        """A reachable free voxel ~2 m from the victim, ~1.1 m above it (camera tilted down)."""
        pl = self.pl
        pl.update(p)
        vm = pl.vm
        reach = np.argwhere(pl.dist >= 0)
        if not len(reach):
            return None
        C = vm.center(reach)
        dh = np.hypot(C[:, 0] - target[0], C[:, 1] - target[1])
        ok = (dh > 1.6) & (dh < 2.8) & (np.abs(C[:, 2] - (target[2] + 1.1)) < 0.4)
        if not ok.any():
            return None
        cost = pl.dist[tuple(reach[ok].T)]
        return C[ok][int(np.argmin(cost))]

    def _floor_frac(self, p) -> float:
        """Fraction of the search area seen at the current flight height."""
        vm = self.pl.vm
        img = vm.slice_image(p[2], band=0.3)
        if self.search_area is None:
            return float((img > 0).mean())
        x0, y0, x1, y1 = self.search_area
        i0, j0 = vm.idx(np.array([[x0, y0, 0]]))[0][:2]
        i1, j1 = vm.idx(np.array([[x1, y1, 0]]))[0][:2]
        sub = img[max(0, i0):i1, max(0, j0):j1]
        return float((sub > 0).mean()) if sub.size else 0.0

    def _home_goal(self):
        return np.array([self.home[0], self.home[1], self.home[2]])

    def _return_time(self, p):
        return 20.0 + 1.6 * np.linalg.norm(p - self.home) / max(self.cruise, 0.1)

    def _go_home(self, t, p):
        self.pl.update(p)
        self.path = self.pl.path_to(self._home_goal())
        if not self.path:                     # home not reachable through known space: land here
            self._say(t, "home not reachable through mapped space - landing in place")
            self._set("LAND", t)
            return
        self.progress = (p.copy(), t)
        self._set("RETURN", t)
