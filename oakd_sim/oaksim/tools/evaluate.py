"""
Closed-loop scenario test suite for the DroNet reflex controller.

For every world x seed: take off, then fly with exactly the control law of
run_dronet_oak.MavlinkBridge (cruise 0.5 m/s, yaw = steer * 0.8, lateral /
vertical depth biases, stop when coll > 0.3, depth < 2 m overrides coll = 1).

Metrics per run: crashes, distance flown, time stuck (< 0.05 m/s while airborne),
minimum ground-truth clearance, mean speed. A run passes with zero crashes AND at
least 20 % of the cruise distance flown (a drone that never moves doesn't pass).

Controllers:
    dronet        CNN + stereo-depth override and biases (default, = run_dronet_oak.py)
    dronet_turn   same, but keeps yawing away instead of freezing when blocked
    dronet_cnn    CNN only (= run_dronet_oak.py --no-depth)
    depth_only    no CNN: steer from depth lateral bias, coll from depth < 2 m
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Optional

import mujoco
import numpy as np

from ..oak.stereo import emulate_depth
from ..sim.core import SimCore
from ..world.generator import Scenario
from .dronet import (DEPTH_COLLISION_MM, DroNetONNX, biases, center_depth_mm, crop_for_model,
                     find_dronet_onnx)

FORWARD_SPEED, MAX_YAW, MAX_LAT, MAX_VERT, COLL_THRESH = 0.5, 0.8, 0.3, 0.2, 0.3


class Clearance:
    """Ground-truth minimum distance between the drone and any world geom."""

    def __init__(self, core: SimCore):
        self.core = core
        m = core.model
        self.mine = sorted(core.drone_geoms)
        self.world = [g for g in range(m.ngeom) if g not in core.drone_geoms and g != core.floor_id]
        self.fromto = np.zeros(6)

    def __call__(self, radius: float = 4.0) -> float:
        m, d = self.core.model, self.core.data
        p = self.core.pos
        best = radius
        frame = self.mine[0]
        for g in self.world:
            if np.linalg.norm(d.geom_xpos[g][:2] - p[:2]) - m.geom_rbound[g] > radius:
                continue
            dist = mujoco.mj_geomDistance(m, d, frame, g, radius, self.fromto)
            best = min(best, dist)
        return float(best)


def fly(sc: Scenario, controller: str = "dronet", seconds: float = 60.0, onnx: Optional[Path] = None,
        hz: float = 15.0, wind: float = 0.0, video: Optional[Path] = None, net=None) -> dict:
    import cv2
    core = SimCore.from_scenario(sc, wind=wind)
    clr = Clearance(core)
    if controller != "depth_only" and net is None:
        net = DroNetONNX(onnx or find_dronet_onnx())
    core.fc.set_mode("GUIDED")
    core.fc.arm(True)
    core.fc.takeoff(1.2, core.pos)
    core.step(4.0)
    vw = None
    if video:
        vw = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), hz, (640, 400))
    dt = 1.0 / hz
    dist = stuck = 0.0
    min_clear = math.inf
    last = core.pos.copy()
    t_end = core.t + seconds
    speeds = []
    while core.t < t_end:
        b = core.oak.capture()
        depth = emulate_depth(b.gt_depth, b.left, core.oak_spec, core.rng)
        d_mm = center_depth_mm(depth)
        lat, ver = biases(depth)
        if controller == "depth_only":
            steer, coll_raw = lat, 0.0
        else:
            steer, coll_raw = net(crop_for_model(b.left))
        override = controller != "dronet_cnn" and 0 < d_mm < DEPTH_COLLISION_MM
        coll = 1.0 if override else coll_raw
        if controller == "dronet_cnn":
            lat = ver = 0.0
        if coll > COLL_THRESH:
            vx = vy = vz = yr = 0.0
            if controller == "dronet_turn":          # the agent's "keep turning away" fix
                yr = MAX_YAW * 0.6 * (1 if lat >= 0 else -1)
        else:
            vx, vy, vz, yr = FORWARD_SPEED, lat * MAX_LAT, ver * MAX_VERT, steer * MAX_YAW
        core.fc.set_velocity_body_frd(vx, vy, vz, yr)
        if vw is not None:
            frame = cv2.cvtColor(b.left, cv2.COLOR_GRAY2BGR)
            cv2.putText(frame, f"steer {steer:+.2f} coll {coll:.2f} depth {d_mm/1000:.2f}m",
                        (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            vw.write(frame)
        core.step(dt)
        p = core.pos
        step = float(np.linalg.norm(p[:2] - last[:2]))
        dist += step
        speeds.append(step / dt)
        if step / dt < 0.05:
            stuck += dt
        last = p.copy()
        min_clear = min(min_clear, clr())
    if vw is not None:
        vw.release()
    core.oak.close()
    return {"world": sc.name, "template": sc.template, "seed": sc.seed, "controller": controller,
            "crashes": len(core.collisions), "first_crash": core.collisions[0] if core.collisions else None,
            "distance_m": round(dist, 2), "mean_speed": round(float(np.mean(speeds)), 3),
            "stuck_s": round(stuck, 1), "min_clearance_m": round(min_clear, 2),
            "passed": len(core.collisions) == 0 and dist >= 0.2 * FORWARD_SPEED * seconds}


def suite(worlds: list[Path], seeds: int = 1, controller: str = "dronet", seconds: float = 60.0,
          onnx: Optional[Path] = None, out: Optional[Path] = None, wind: float = 0.0) -> dict:
    net = None if controller == "depth_only" else DroNetONNX(onnx or find_dronet_onnx())
    runs = []
    for wp in worlds:
        base = Scenario.load(wp)
        for k in range(seeds):
            sc = Scenario.from_dict({**base.__dict__, "seed": base.seed + k})
            t0 = time.time()
            r = fly(sc, controller, seconds, net=net, wind=wind)
            r["wall_s"] = round(time.time() - t0, 1)
            runs.append(r)
            print(f"{'PASS' if r['passed'] else 'FAIL'}  {r['world']:24s} seed={r['seed']:<6} "
                  f"dist={r['distance_m']:6.1f}m crashes={r['crashes']} stuck={r['stuck_s']:5.1f}s "
                  f"min_clear={r['min_clearance_m']:.2f}m")
    n = len(runs)
    summary = {"controller": controller, "runs": n,
               "pass_rate": round(sum(r["passed"] for r in runs) / max(1, n), 3),
               "crashes_per_100m": round(100 * sum(r["crashes"] for r in runs)
                                         / max(1e-6, sum(r["distance_m"] for r in runs)), 2),
               "mean_distance_m": round(float(np.mean([r["distance_m"] for r in runs])), 2),
               "mean_stuck_s": round(float(np.mean([r["stuck_s"] for r in runs])), 1),
               "details": runs}
    print(f"\n{controller}: pass rate {summary['pass_rate']*100:.0f}% over {n} runs, "
          f"{summary['crashes_per_100m']} crashes/100 m, mean distance {summary['mean_distance_m']} m")
    if out:
        Path(out).write_text(json.dumps(summary, indent=2))
    return summary
