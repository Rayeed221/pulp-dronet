#!/usr/bin/env python3
"""
Fly a simulated drone through a .ply scene, insert obstacle models into its
point of view, and let a depth-based autopilot avoid them on the way from
A to B.

    python fly_ply.py scene.ply                       # interactive, fly by hand
    python fly_ply.py scene.ply --start 0 0 1.5 --goal 20 5 1.5
    python fly_ply.py scene.ply --headless --goal 20 5 1.5 --insert 6:person 12:wall --record out.mp4

See README.md for the key map.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from avoidance import DepthAvoidance
from drone import Drone
from obstacles import DEFAULT_SIZE, KINDS
from scene import Scene, camera_basis

KEYS_HELP = [
    "W/S fwd/back  A/D strafe  R/F up/down  Q/E yaw   I/K camera pitch",
    "SPACE autopilot on/off   G goal at crosshair   B goal = start   (click map = goal)",
    "1-6 obstacle type  O insert in view  U undo  C clear  [ ] distance",
    "V depth panel  P screenshot  ESC quit",
]


# --------------------------------------------------------------------------- #
class Sim:
    def __init__(self, a):
        t0 = time.time()
        print(f"loading {a.ply} ...", flush=True)
        self.scene = Scene(a.ply, up_axis=a.up_axis, scale=a.scale, voxel=a.voxel,
                           max_points=a.max_points, recenter=not a.no_recenter)
        s = self.scene
        print(f"  {s.n_raw:,} points -> {len(s.pts):,} (voxel {s.voxel:.3f} m, "
              f"splat {s.spacing:.3f} m) in {time.time() - t0:.1f}s")
        print(f"  bounds  min {np.round(s.bmin, 2)}  max {np.round(s.bmax, 2)}  [x, y, z up, metres]")

        self.a = a
        self.goals = [np.array(g, float) for g in (a.goal or [])]
        self.goal_idx = 0
        start = np.array(a.start, float) if a.start else self._auto_start()
        if a.yaw is not None:
            yaw = np.deg2rad(a.yaw)
        elif self.goals:
            d = self.goals[0] - start
            yaw = np.arctan2(d[1], d[0])
        else:
            yaw = 0.0
        self.start = start.copy()
        self.drone = Drone(start, yaw, radius=a.radius)
        c = s.clearance(start)
        if c < a.radius:
            print(f"  WARNING: start {np.round(start, 2)} is inside geometry (clearance {c:.2f} m)")
        self.pl = DepthAvoidance(a.width, a.height, a.hfov, a.far, radius=a.radius,
                                 margin=a.margin, max_speed=a.speed)
        self.f = (a.width / 2) / np.tan(np.deg2rad(a.hfov) / 2)
        self.autopilot = bool(self.goals) and a.headless or a.autostart
        self.t = 0.0
        self.collisions, self.in_collision = 0, False
        self.min_clear = 9e9
        self.kind_idx = 0
        self.obs_dist = a.obstacle_distance
        self.pending = sorted(self._parse_inserts(a.insert))
        self.done = False
        self.reached = False
        self.cmd_until = {}                # key -> expiry for held-key emulation
        self.map_alt = None
        self.show_depth = True
        self.rgb = self.depth = None
        self.plan = None

    # -------------------------------------------------------------- setup --
    def _auto_start(self):
        s = self.scene
        c = (s.bmin + s.bmax) / 2
        rng = np.random.default_rng(0)
        for _ in range(500):
            p = np.array([rng.uniform(s.bmin[0], s.bmax[0]), rng.uniform(s.bmin[1], s.bmax[1]),
                          s.bmin[2] + min(1.5, 0.5 * (s.bmax[2] - s.bmin[2]))])
            if s.clearance(p) > 1.0:
                print(f"  auto start {np.round(p, 2)} (use --start x y z to choose)")
                return p
        return c

    def _parse_inserts(self, items):
        out = []
        for it in items or []:
            parts = it.split(":")
            out.append((float(parts[0]), parts[1], float(parts[2]) if len(parts) > 2 else self.a.obstacle_distance))
        return out

    # ----------------------------------------------------------- obstacles --
    def insert_obstacle(self, kind=None, dist=None):
        kind = kind or KINDS[self.kind_idx]
        if kind == "custom" and not self.a.obstacle_ply:
            print("custom obstacle needs --obstacle-ply model.ply")
            return None
        dist = self.obs_dist if dist is None else dist
        d = self.drone
        fwd = d.forward_vec()
        # never place the model behind a wall that is closer than the requested distance
        if self.depth is not None:
            cy, cx = self.depth.shape[0] // 2, self.depth.shape[1] // 2
            zc = self.depth[cy - 2:cy + 3, cx - 2:cx + 3].min()
            if np.isfinite(zc):
                dist = min(dist, max(1.5, zc - 1.0))
        size = self.a.obstacle_size or DEFAULT_SIZE[kind]
        xy = d.pos[:2] + fwd[:2] * dist
        g = self.scene.ground_z(xy[0], xy[1], d.pos[2])
        yaw = d.yaw - np.pi / 2 if kind == "wall" else d.yaw
        if g is not None and kind != "sphere":
            ob = self.scene.add_obstacle(kind, (xy[0], xy[1], 0), yaw, size, self.a.obstacle_ply, ground=g)
        elif g is not None:
            ob = self.scene.add_obstacle(kind, (xy[0], xy[1], d.pos[2]), yaw, size, self.a.obstacle_ply)
        else:
            ob = self.scene.add_obstacle(kind, (xy[0], xy[1], d.pos[2]), yaw, size, self.a.obstacle_ply)
        print(f"[{self.t:6.2f}s] inserted {kind} {dist:.1f} m ahead at {np.round(ob['center'], 2)}")
        return ob

    # --------------------------------------------------------------- goals --
    @property
    def goal(self):
        return self.goals[self.goal_idx] if self.goal_idx < len(self.goals) else None

    def set_goal(self, p):
        self.goals = [np.array(p, float)]
        self.goal_idx = 0
        self.reached = False
        self.pl.hist.clear()
        print(f"goal set to {np.round(p, 2)}")

    def goal_from_crosshair(self):
        if self.depth is None:
            return
        cy, cx = self.depth.shape[0] // 2, self.depth.shape[1] // 2
        z = self.depth[cy - 2:cy + 3, cx - 2:cx + 3].min()
        z = min(z if np.isfinite(z) else self.a.far, self.a.far)
        right, down, fwd = camera_basis(self.drone.yaw, self.drone.pitch)
        p = self.drone.pos + fwd * max(z - 0.8, 0.5)
        self.set_goal(p)

    # ---------------------------------------------------------------- step --
    def manual_cmd(self, now):
        on = lambda k: self.cmd_until.get(k, 0) > now
        v = self.a.speed
        body = np.array([(on('w') - on('s')) * v, (on('a') - on('d')) * v, (on('r') - on('f')) * v * 0.7])
        wz = (on('q') - on('e')) * 1.0
        self.drone.pitch = float(np.clip(self.drone.pitch + (on('i') - on('k')) * 0.02, -0.6, 0.6))
        return body, wz

    def step(self, now=0.0):
        a, d = self.a, self.drone
        dt = 1.0 / a.fps
        self.t += dt
        while self.pending and self.pending[0][0] <= self.t:
            _, kind, dist = self.pending.pop(0)
            self.insert_obstacle(kind, dist)

        self.rgb, self.depth = self.scene.render(d.pos, d.yaw, d.pitch, a.width, a.height,
                                                 a.hfov, far=a.far)
        body, wz = self.manual_cmd(now) if not self.autopilot else (np.zeros(3), 0.0)
        self.plan = None
        if self.autopilot and self.goal is not None:
            g = self.goal
            if np.linalg.norm(g - d.pos) < a.goal_radius:
                print(f"[{self.t:6.2f}s] reached goal {self.goal_idx + 1}/{len(self.goals)} at {np.round(d.pos, 2)}")
                self.goal_idx += 1
                self.pl.hist.clear()
                if self.goal is None:
                    self.reached, self.autopilot, self.done = True, False, a.headless
            else:
                right, down, fwd = camera_basis(d.yaw, d.pitch)
                R = np.stack([right, down, fwd])
                speed = float(np.linalg.norm(d.vel))
                self.plan = self.pl.plan(self.depth, R, d.pos, g, speed, dt)
                body, wz = self.plan["body_vel"], self.plan["yaw_rate"]
        col = d.step(body, wz, dt, self.scene)
        if col and not self.in_collision:
            self.collisions += 1
            print(f"[{self.t:6.2f}s] COLLISION at {np.round(d.pos, 2)}")
        self.in_collision = col
        self.min_clear = min(self.min_clear, self.scene.clearance(d.pos))
        if a.max_time and self.t >= a.max_time:
            self.done = True


# --------------------------------------------------------------------------- #
# drawing
# --------------------------------------------------------------------------- #
def project(sim, p):
    """Project world point into the POV image. Returns (u, v) or None."""
    d = sim.drone
    right, down, fwd = camera_basis(d.yaw, d.pitch)
    rel = p - d.pos
    z = rel @ fwd
    if z < 0.2:
        return None
    u = (rel @ right) / z * sim.f + (sim.a.width - 1) / 2
    v = (rel @ down) / z * sim.f + (sim.a.height - 1) / 2
    return u, v, z


def draw_pov(sim, scale=2):
    a = sim.a
    rgb = cv2.cvtColor(sim.rgb, cv2.COLOR_RGB2BGR)
    depth = np.where(np.isfinite(sim.depth), sim.depth, a.far)
    dcol = cv2.applyColorMap((255 - np.clip(depth / a.far, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    dcol[~np.isfinite(sim.depth)] = (30, 30, 30)
    rgb = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    dcol = cv2.resize(dcol, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    H, W = rgb.shape[:2]

    # planner overlay: chosen ray + blocked region (clearance below stopping distance)
    if sim.plan is not None and sim.pl.last:
        L = sim.pl.last
        blocked = (L["clr"] < L["need"]).astype(np.uint8)
        m = cv2.resize(blocked, (W, H), interpolation=cv2.INTER_NEAREST)
        tint = rgb.copy()
        tint[m > 0] = (0, 0, 255)
        rgb = cv2.addWeighted(rgb, 0.78, tint, 0.22, 0)
        ix, iy = L["sel"]
        cv2.circle(rgb, (int((ix + .5) * a.width / sim.pl.w * scale), int((iy + .5) * a.height / sim.pl.h * scale)),
                   9, (0, 255, 0), 2)
    for g in sim.goals[sim.goal_idx:]:
        pr = project(sim, g)
        if pr and 0 <= pr[0] < a.width and 0 <= pr[1] < a.height:
            c = (int(pr[0] * scale), int(pr[1] * scale))
            cv2.drawMarker(rgb, c, (0, 255, 255), cv2.MARKER_DIAMOND, 18, 2)
            cv2.putText(rgb, f"goal {pr[2]:.1f}m", (c[0] + 10, c[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
    cx, cy = W // 2, H // 2
    cv2.line(rgb, (cx - 8, cy), (cx + 8, cy), (255, 255, 255), 1)
    cv2.line(rgb, (cx, cy - 8), (cx, cy + 8), (255, 255, 255), 1)

    d = sim.drone
    mode = "AUTOPILOT" if sim.autopilot else "MANUAL"
    extra = ""
    if sim.plan is not None:
        extra = " BLOCKED" if sim.plan["blocked"] else (" ESCAPE" if sim.plan["escaping"] else "")
    g = sim.goal
    lines = [f"{mode}{extra}   t={sim.t:5.1f}s",
             f"pos {d.pos[0]:6.1f} {d.pos[1]:6.1f} {d.pos[2]:5.1f}  spd {np.linalg.norm(d.vel):.1f} m/s",
             f"goal dist {np.linalg.norm(g - d.pos):.1f} m" if g is not None else "no goal",
             f"obstacles {len(sim.scene.obstacles)}  insert: {KINDS[sim.kind_idx]} @ {sim.obs_dist:.1f} m",
             f"collisions {sim.collisions}   min clearance {sim.min_clear:.2f} m"]
    for i, t in enumerate(lines):
        cv2.putText(rgb, t, (8, 18 + 17 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
        cv2.putText(rgb, t, (8, 18 + 17 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    if sim.in_collision:
        cv2.rectangle(rgb, (0, 0), (W - 1, H - 1), (0, 0, 255), 6)
    cv2.putText(dcol, f"depth 0-{a.far:.0f} m (red=near)", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    out = np.hstack([rgb, dcol]) if sim.show_depth else rgb
    if not a.headless:
        pad = 18 * len(KEYS_HELP) + 8
        bar = np.zeros((pad, out.shape[1], 3), np.uint8)
        for i, t in enumerate(KEYS_HELP):
            cv2.putText(bar, t, (8, 16 + 18 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
        out = np.vstack([out, bar])
    return out


class TopMap:
    """Top-down slice of the cloud around the drone's altitude, with path/goal/obstacles."""

    def __init__(self, scene, size=640, slice_h=1.2):
        self.scene, self.size, self.slice_h = scene, size, slice_h
        lo, hi = scene.bmin[:2], scene.bmax[:2]
        self.scale = (size - 40) / max((hi - lo).max(), 1e-6)
        self.origin = lo - 20 / self.scale
        self.base, self.alt = None, None

    def to_px(self, xy):
        p = (np.asarray(xy) - self.origin) * self.scale
        return int(p[0]), int(self.size - p[1])

    def to_world(self, px, py):
        return np.array([px / self.scale + self.origin[0], (self.size - py) / self.scale + self.origin[1]])

    def _build(self, z):
        s = self.scene
        m = np.abs(s.pts[:, 2] - z) < self.slice_h
        img = np.full((self.size, self.size, 3), 18, np.uint8)
        if m.any():
            p = s.pts[m]
            px = ((p[:, 0] - self.origin[0]) * self.scale).astype(int)
            py = (self.size - (p[:, 1] - self.origin[1]) * self.scale).astype(int)
            ok = (px >= 0) & (px < self.size) & (py >= 0) & (py < self.size)
            img[py[ok], px[ok]] = (s.cols[m][ok][:, ::-1] * 0.8 + 40).clip(0, 255).astype(np.uint8)
            img = cv2.dilate(img, np.ones((2, 2), np.uint8))
        self.base, self.alt = img, z

    def draw(self, sim):
        d = sim.drone
        if self.alt is None or abs(d.pos[2] - self.alt) > 0.3:
            self._build(d.pos[2])
        img = self.base.copy()
        for o in sim.scene.obstacles:
            for p in o["pts"][::3]:
                cv2.circle(img, self.to_px(p[:2]), 1, (60, 60, 255), -1)
        if len(d.path) > 1:
            pts = np.array([self.to_px(p[:2]) for p in d.path[::3]], np.int32)
            cv2.polylines(img, [pts], False, (255, 200, 0), 1)
        cv2.circle(img, self.to_px(sim.start[:2]), 5, (255, 255, 0), 1)
        for i, g in enumerate(sim.goals):
            c = self.to_px(g[:2])
            cv2.drawMarker(img, c, (0, 255, 255), cv2.MARKER_STAR if i >= sim.goal_idx else cv2.MARKER_TILTED_CROSS, 14, 2)
        c = self.to_px(d.pos[:2])
        for sgn in (-1, 1):  # FOV edges
            ang = d.yaw + sgn * np.deg2rad(sim.a.hfov / 2)
            e = d.pos[:2] + 2.5 * np.array([np.cos(ang), np.sin(ang)])
            cv2.line(img, c, self.to_px(e), (90, 90, 90), 1)
        tip = self.to_px(d.pos[:2] + 0.8 * d.forward_vec()[:2])
        cv2.circle(img, c, 6, (0, 255, 0), -1)
        cv2.line(img, c, tip, (0, 255, 0), 2)
        cv2.putText(img, f"top view (slice z={d.pos[2]:.1f}+-{self.slice_h:.1f} m)  click = set goal",
                    (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1)
        return img


# --------------------------------------------------------------------------- #
def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("ply", help="scene .ply (point cloud or mesh)")
    p.add_argument("--up-axis", default="z", choices=["z", "y", "-y", "-z"],
                   help="which file axis points up (default z; many scans use y or -y)")
    p.add_argument("--scale", type=float, default=1.0, help="multiply file units by this to get metres")
    p.add_argument("--no-recenter", action="store_true", help="keep the file's own origin")
    p.add_argument("--voxel", type=float, default=0.05, help="downsample voxel size in metres")
    p.add_argument("--max-points", type=int, default=1_500_000)
    p.add_argument("--start", type=float, nargs=3, metavar=("X", "Y", "Z"))
    p.add_argument("--goal", type=float, nargs=3, metavar=("X", "Y", "Z"), action="append",
                   help="goal point; repeat for several waypoints")
    p.add_argument("--yaw", type=float, help="initial heading in degrees (default: toward first goal)")
    p.add_argument("--autostart", action="store_true", help="engage autopilot immediately (needs --goal)")
    p.add_argument("--speed", type=float, default=1.5, help="max speed m/s")
    p.add_argument("--radius", type=float, default=0.25, help="drone collision radius m")
    p.add_argument("--margin", type=float, default=0.30, help="extra safety margin the planner keeps m")
    p.add_argument("--goal-radius", type=float, default=0.6)
    p.add_argument("--width", type=int, default=320)
    p.add_argument("--height", type=int, default=240)
    p.add_argument("--hfov", type=float, default=73.0, help="camera horizontal FOV deg (OAK-D Lite mono ~73)")
    p.add_argument("--far", type=float, default=12.0, help="max sensing/render range m")
    p.add_argument("--fps", type=float, default=30.0, help="simulation rate")
    p.add_argument("--obstacle-distance", type=float, default=3.5)
    p.add_argument("--obstacle-size", type=float, default=None)
    p.add_argument("--obstacle-ply", help="custom obstacle model (.ply) for obstacle type 6 / --insert T:custom")
    p.add_argument("--insert", action="append", metavar="T:KIND[:DIST]",
                   help="insert obstacle KIND (box|wall|pole|sphere|person|custom) DIST m ahead of the drone at "
                        "sim-time T seconds; repeatable")
    p.add_argument("--headless", action="store_true", help="no windows; run until goal(s) reached / --max-time")
    p.add_argument("--max-time", type=float, default=0.0, help="stop after this many sim seconds")
    p.add_argument("--record", help="write the POV view to this .mp4")
    p.add_argument("--save-map", help="write the final top-view image (png)")
    p.add_argument("--save-frames", help="directory for POV frames")
    p.add_argument("--save-every", type=int, default=15)
    p.add_argument("--log", help="write the trajectory to this csv")
    a = p.parse_args()
    if a.headless and not a.max_time:
        a.max_time = 180.0
    return a


def main():
    a = parse_args()
    sim = Sim(a)
    topmap = TopMap(sim.scene)
    writer = None
    if a.save_frames:
        Path(a.save_frames).mkdir(parents=True, exist_ok=True)

    def on_mouse(ev, x, y, flags, _):
        if ev == cv2.EVENT_LBUTTONDOWN and x < topmap.size and y < topmap.size:
            xy = topmap.to_world(x, y)
            sim.set_goal([xy[0], xy[1], sim.drone.pos[2]])
            sim.autopilot = True

    if not a.headless:
        cv2.namedWindow("Drone POV", cv2.WINDOW_AUTOSIZE)
        cv2.namedWindow("Map", cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback("Map", on_mouse)

    frame_i, t_wall = 0, time.time()
    try:
        while not sim.done:
            now = time.time()
            sim.step(now)
            view = draw_pov(sim)
            if a.record and writer is None:
                h, w = view.shape[:2]
                writer = cv2.VideoWriter(a.record, cv2.VideoWriter_fourcc(*"mp4v"), a.fps, (w, h))
            if writer:
                writer.write(view)
            if a.save_frames and frame_i % a.save_every == 0:
                cv2.imwrite(str(Path(a.save_frames) / f"pov_{frame_i:05d}.png"), view)
            frame_i += 1
            if a.headless:
                if frame_i % 150 == 0:
                    print(f"  t={sim.t:5.1f}s pos={np.round(sim.drone.pos, 1)} "
                          f"obstacles={len(sim.scene.obstacles)}", flush=True)
                continue

            cv2.imshow("Drone POV", view)
            cv2.imshow("Map", topmap.draw(sim))
            k = cv2.waitKey(1) & 0xFF
            if k != 255:
                ch = chr(k).lower() if 32 <= k < 127 else ""
                if k == 27:
                    break
                elif ch in "wasdrfqeik":
                    sim.cmd_until[ch] = now + 0.25
                    if sim.autopilot and ch in "wasdrfqe":
                        sim.autopilot = False
                elif ch == " ":
                    if sim.goal is None:
                        print("no goal yet: press G (goal at crosshair) or click on the map")
                    else:
                        sim.autopilot = not sim.autopilot
                        sim.reached = False
                elif ch == "g":
                    sim.goal_from_crosshair()
                elif ch == "b":
                    sim.set_goal(sim.start)
                elif ch in "123456":
                    sim.kind_idx = int(ch) - 1
                elif ch == "o":
                    sim.insert_obstacle()
                elif ch == "u":
                    sim.scene.remove_last_obstacle()
                elif ch == "c":
                    sim.scene.clear_obstacles()
                elif ch == "[":
                    sim.obs_dist = max(1.0, sim.obs_dist - 0.5)
                elif ch == "]":
                    sim.obs_dist = min(a.far - 1, sim.obs_dist + 0.5)
                elif ch == "v":
                    sim.show_depth = not sim.show_depth
                elif ch == "p":
                    fn = f"screenshot_{int(time.time())}.png"
                    cv2.imwrite(fn, view)
                    print("saved", fn)
            # real-time pacing
            sleep = 1.0 / a.fps - (time.time() - now)
            if sleep > 0:
                time.sleep(sleep)
    except KeyboardInterrupt:
        pass
    finally:
        if writer:
            writer.release()
        if a.save_map:
            cv2.imwrite(a.save_map, topmap.draw(sim))
        if a.log:
            with open(a.log, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["x", "y", "z"])
                w.writerows(sim.drone.path)
        if not a.headless:
            cv2.destroyAllWindows()

    d = sim.drone
    print("\n=== flight summary ===")
    print(f"  sim time        {sim.t:.1f} s")
    print(f"  distance flown  {d.distance:.1f} m")
    print(f"  obstacles       {len(sim.scene.obstacles)} inserted")
    print(f"  collisions      {sim.collisions}")
    print(f"  min clearance   {sim.min_clear:.2f} m (drone radius {a.radius} m)")
    if sim.goals:
        print(f"  goal reached    {'yes' if sim.reached else 'NO'}")
    sys.exit(0 if (sim.reached or not sim.goals) and sim.collisions == 0 else 1)


if __name__ == "__main__":
    main()
