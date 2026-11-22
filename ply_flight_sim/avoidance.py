"""
Depth-image obstacle avoidance (VFH-style, 3-D) with go-to-goal steering.

The planner sees ONLY what an onboard depth camera (e.g. OAK-D Lite stereo)
would give it: a metric depth image from the drone's point of view.  Obstacles
inserted into the scene show up in that image, so they are avoided like any
other geometry - the planner has no knowledge of the map or of what an
"obstacle model" is.

Algorithm (every frame):
  1. min-pool the depth image to a coarse grid of viewing rays.
  2. for each depth band, inflate the pixels in that band by the drone radius
     (+margin) projected at the band's near edge -> "clearance map": how far the
     drone can fly along each ray before it would touch something.
  3. among rays whose clearance exceeds the stopping distance choose the one
     closest to the goal direction (with hysteresis + preference for open space).
  4. command velocity along that ray and yaw toward it; slow down when the free
     distance is short or the ray is far from the heading.
  5. if progress towards the goal stalls (dead end / concave obstacle) side-step
     for a few seconds.
"""

from __future__ import annotations

from collections import deque

import cv2
import numpy as np

BANDS = np.array([0.35, 0.6, 0.9, 1.3, 1.8, 2.4, 3.2, 4.3, 5.7, 7.5, 10.0], np.float32)


class DepthAvoidance:
    def __init__(self, width, height, hfov_deg, far, radius=0.25, margin=0.30,
                 max_speed=1.5, decel=2.0, pool=4):
        self.W, self.H, self.far = width, height, far
        self.pool = pool
        self.f = (width / 2) / np.tan(np.deg2rad(hfov_deg) / 2) / pool   # focal in pooled px
        self.w, self.h = width // pool, height // pool
        u = (np.arange(self.w) + 0.5 - self.w / 2) / self.f
        v = (np.arange(self.h) + 0.5 - self.h / 2) / self.f
        U, V = np.meshgrid(u, v)
        rays = np.stack([U, V, np.ones_like(U)], -1)                    # cam: x right, y down, z fwd
        self.rays = rays / np.linalg.norm(rays, axis=-1, keepdims=True)
        self.az = np.arctan2(U, 1.0)                                    # + = right
        self.el = -np.arctan2(V, np.sqrt(1 + U ** 2))                   # + = up
        self.R_tot = radius + margin
        self.max_speed, self.decel = max_speed, decel
        self.prev_ray = np.array([0.0, 0.0, 1.0])
        self.hist = deque()                                             # (t, dist_to_goal)
        self.escape_until, self.escape_side, self.t = -1.0, 1.0, 0.0
        self.last = {}

    # ------------------------------------------------------------------ #
    def clearance_map(self, depth):
        d = np.where(np.isfinite(depth), depth, self.far).astype(np.float32)
        p = self.pool
        d = d[:self.h * p, :self.w * p].reshape(self.h, p, self.w, p).min(axis=(1, 3))
        clr = np.full(d.shape, self.far, np.float32)
        edges = np.append(BANDS, self.far)
        for k in range(len(BANDS) - 1, -1, -1):                         # near bands overwrite far ones
            lo, hi = edges[k], edges[k + 1]
            m = ((d >= lo) & (d < hi)).astype(np.uint8)
            if not m.any():
                continue
            r = int(min(np.ceil(self.f * self.R_tot / lo), 45))
            m = cv2.dilate(m, np.ones((2 * r + 1, 2 * r + 1), np.uint8))
            clr[m > 0] = np.minimum(clr[m > 0], lo)
        # anything closer than the first band blocks everything it covers
        close = (d < BANDS[0]).astype(np.uint8)
        if close.any():
            r = int(min(np.ceil(self.f * self.R_tot / 0.35), 45))
            close = cv2.dilate(close, np.ones((2 * r + 1, 2 * r + 1), np.uint8))
            clr[close > 0] = 0.0
        return clr, d

    # ------------------------------------------------------------------ #
    def plan(self, depth, R_world_to_cam, drone_pos, goal, speed, dt):
        """
        depth: HxW metric depth.  R_world_to_cam: 3x3 (rows right,down,fwd).
        Returns dict(body_vel=(fwd,left,up), yaw_rate, ...).
        """
        self.t += dt
        clr, dpool = self.clearance_map(depth)
        to_goal = np.asarray(goal, float) - drone_pos
        dist = float(np.linalg.norm(to_goal))
        g = R_world_to_cam @ (to_goal / max(dist, 1e-6))                # goal direction, camera frame

        # ---- stall / dead-end detection -------------------------------------
        self.hist.append((self.t, dist))
        while self.hist and self.t - self.hist[0][0] > 8.0:
            self.hist.popleft()
        if (self.t >= self.escape_until and self.hist and self.t - self.hist[0][0] > 7.5
                and self.hist[0][1] - min(h[1] for h in self.hist) < 0.4 and dist > 1.0):
            left_open = clr[:, : self.w // 2].mean() > clr[:, self.w // 2:].mean()
            self.escape_side = -1.0 if left_open else 1.0
            self.escape_until = self.t + 4.0
            self.hist.clear()
        escaping = self.t < self.escape_until
        if escaping:                                                    # aim sideways (+ a bit up)
            a = self.escape_side * np.pi / 2
            gx, gz = g[0], g[2]
            g = np.array([gx * np.cos(a) + gz * np.sin(a), g[1] - 0.35,
                          -gx * np.sin(a) + gz * np.cos(a)])
            g /= np.linalg.norm(g)

        # ---- choose a direction ------------------------------------------
        v_now = max(speed, 0.3)
        need = 0.7 + v_now ** 2 / (2 * self.decel)                      # stopping distance + slack
        L = min(self.far, max(4.5, need + 1.5))
        ang_goal = np.arccos(np.clip(self.rays @ g, -1, 1))
        ang_prev = np.arccos(np.clip(self.rays @ self.prev_ray, -1, 1))
        cost = ang_goal + 0.25 * ang_prev + 1.3 * (1 - np.minimum(clr, L) / L)
        feasible = clr >= need
        blocked = not feasible.any()
        if blocked:
            iy, ix = np.unravel_index(np.argmax(clr), clr.shape)        # most open ray
        else:
            c = np.where(feasible, cost, np.inf)
            iy, ix = np.unravel_index(np.argmin(c), c.shape)
        ray = self.rays[iy, ix]
        self.prev_ray = ray
        az, el, free = float(self.az[iy, ix]), float(self.el[iy, ix]), float(clr[iy, ix])

        # ---- speed ----------------------------------------------------------
        if blocked:
            v = 0.0
        else:
            v_stop = np.sqrt(2 * self.decel * max(free - 0.7, 0.0))
            v = min(self.max_speed, v_stop, 0.9 * dist + 0.1 if not escaping else self.max_speed)
            v *= max(0.15, np.cos(az) ** 2)
        body = np.array([ray[2], -ray[0], -ray[1]]) * v                 # (fwd, left, up)
        # yaw > 0 is counter-clockwise (left); az > 0 means the ray is to the right
        if blocked:                                                     # spin toward the roomier side
            right_roomier = clr[:, self.w // 2:].mean() > clr[:, : self.w // 2].mean()
            yaw_rate = -1.0 if right_roomier else 1.0
        else:
            yaw_rate = -2.0 * az
        self.last = dict(clr=clr, depth_pool=dpool, sel=(ix, iy), blocked=blocked,
                         escaping=escaping, free=free, need=need)
        return dict(body_vel=body, yaw_rate=float(yaw_rate), blocked=blocked,
                    escaping=escaping, free=free)
