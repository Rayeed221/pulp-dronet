"""
Auto-labelled dataset recorder.

An "expert" that can see ground-truth depth flies through randomly generated
worlds. Every frame is saved exactly as DroNet sees it (OAK left camera, crop
122,36 -> 517,364, resize 200x200) with labels computed from ground truth:

    steer      [-1, 1]  expert yaw-rate command / max yaw rate (+ = turn right)
    collision  0 / 1    1 when the median GT depth of the central ROI < 2 m
                        (same rule as the DroNet training labels / ToF threshold)

The expert sometimes heads straight at obstacles on purpose (and brakes at
~0.9 m) so that collision=1 examples are not rare.

Output:  OUT/images/*.png  +  OUT/labels.csv  +  OUT/worlds/*.yaml
"""

from __future__ import annotations

import csv
import math
import random
import time
from pathlib import Path

import numpy as np

from ..world.generator import Scenario, random_scenario
from ..sim.core import SimCore
from .dronet import DEPTH_COLLISION_MM, center_depth_mm, crop_for_model

MAX_YAW = 0.8


class Expert:
    """Ground-truth-depth wanderer."""

    def __init__(self, rng: random.Random, speed: float = 0.8):
        self.rng, self.speed = rng, speed
        self.mode, self.mode_t = "wander", 0.0
        self.yaw_rate = 0.0

    def act(self, gt_depth: np.ndarray, t: float) -> tuple[float, float]:
        h, w = gt_depth.shape
        band = gt_depth[int(h * 0.35):int(h * 0.65)]
        cols = np.percentile(band, 10, axis=0)                    # nearest-ish per column
        sectors = np.array_split(cols, 9)
        free = np.array([s.min() for s in sectors])
        centre = center_depth_mm(gt_depth * 1000.0) / 1000.0
        if t > self.mode_t:                                      # switch behaviour now and then
            self.mode = self.rng.choices(["wander", "approach"], [0.75, 0.25])[0]
            self.mode_t = t + self.rng.uniform(2, 6)
        if self.mode == "approach" and centre > 0.9:
            target = 4                                            # straight at whatever is ahead
        else:
            target = int(np.argmax(free + np.array([self.rng.uniform(0, 0.3) for _ in range(9)])))
        err = (target - 4) / 4.0                                  # -1 .. 1, + = right sector
        desired = MAX_YAW * float(np.clip(1.5 * err, -1, 1))
        if centre < 1.0 and self.mode != "approach":
            desired = MAX_YAW * (1.0 if free[5:].mean() >= free[:4].mean() else -1.0)
        self.yaw_rate += 0.3 * (desired - self.yaw_rate)
        v = self.speed * float(np.clip((centre - 0.9) / 1.5, 0.0, 1.0))
        return v, self.yaw_rate


def record(out: Path, episodes: int = 10, seconds: float = 40.0, hz: float = 10.0,
           templates=None, seed: int = 0, preview: bool = False, worlds=None,
           policy=None, beta: float = 0.5) -> Path:
    """worlds: list of YAML paths to cycle through (else random worlds).
    policy:  path to a DroNet ONNX -> DAgger: the learned policy flies (with prob 1-beta per
             step), the expert still provides every label, so the dataset covers the states
             the model actually gets itself into."""
    import cv2
    out = Path(out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "worlds").mkdir(exist_ok=True)
    rng = random.Random(seed)
    new = not (out / "labels.csv").exists()
    f = open(out / "labels.csv", "a", newline="", encoding="utf-8")
    w = csv.writer(f)
    if new:
        w.writerow(["image", "steer", "collision", "gt_depth_m", "world", "episode", "t"])
    n_total = n_coll = 0
    net = None
    if policy:
        from .dronet import DroNetONNX
        net = DroNetONNX(Path(policy))
    worlds = [Path(w) for w in (worlds or [])]
    for ep in range(episodes):
        if worlds:
            sc = Scenario.load(worlds[ep % len(worlds)])
            if ep >= len(worlds):                     # 2nd pass over the list: new layout
                sc.seed += 7919 * (ep // len(worlds))
        else:
            tpl = rng.choice(templates) if templates else None
            sc = random_scenario(tpl, seed=rng.randint(0, 10**6))
        sc.spawn = (sc.spawn[0], sc.spawn[1], rng.uniform(-180, 180) if sc.template not in
                    ("corridor", "dhaka_alley") else 0.0)
        sc.save(out / "worlds" / f"ep{ep:04d}_{sc.name}.yaml")
        core = SimCore.from_scenario(sc, wind=rng.uniform(0, 0.4))
        core.fc.set_mode("GUIDED")
        core.fc.arm(True)
        core.fc.takeoff(rng.uniform(0.8, 1.8), core.pos)
        core.step(4.0)
        expert = Expert(rng)
        t0, dt = time.time(), 1.0 / hz
        i = 0
        while core.t < 4.0 + seconds:
            b = core.oak.capture()
            v, yr = expert.act(b.gt_depth, core.t)
            if net is not None and rng.random() > beta:              # DAgger: policy flies
                ps, pc = net(crop_for_model(b.left))
                core.fc.set_velocity_body_frd(0.0 if pc > 0.5 else 0.8 * (1 - pc), 0.0, 0.0,
                                              ps * MAX_YAW)
            else:
                core.fc.set_velocity_body_frd(v, 0.0, 0.0, yr)         # FRD: + yaw = right
            d_mm = center_depth_mm((b.gt_depth * 1000.0).astype(np.float32))
            coll = int(0 < d_mm < DEPTH_COLLISION_MM)
            name = f"ep{ep:04d}_{i:05d}.png"
            cv2.imwrite(str(out / "images" / name), crop_for_model(b.left))
            w.writerow([name, round(float(np.clip(yr / MAX_YAW, -1, 1)), 4), coll,
                        round(d_mm / 1000.0, 3), sc.name, ep, round(core.t, 2)])
            n_total += 1
            n_coll += coll
            i += 1
            if preview:
                cv2.imshow("recorder (DroNet view)", cv2.resize(crop_for_model(b.left), (400, 400)))
                cv2.waitKey(1)
            core.step(dt)
            if core.collisions and core.collisions[-1]["t"] > core.t - dt:
                break                                                  # expert crashed: next world
        core.oak.close()
        print(f"episode {ep+1}/{episodes}: {sc.template:11s} {i:4d} frames, "
              f"{len(core.collisions)} crashes, {time.time()-t0:5.1f}s wall")
    f.close()
    print(f"\n{n_total} frames, {n_coll} with collision=1 ({100*n_coll/max(1,n_total):.0f}%) -> {out}")
    return out
