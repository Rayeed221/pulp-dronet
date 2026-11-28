"""
Skills: the bounded actions the LLM is allowed to call.

Every skill is time-limited, clamps its own arguments, runs through the
ControlLoop (so the SafetyGovernor filters every tick) and returns a small
JSON-able report of what *actually* happened - including safety events - so the
LLM can re-plan when it gets blocked.
"""

from __future__ import annotations

import math
import threading
import time
from typing import Callable, Optional

from .backends import Backend
from .control import Behavior, ControlLoop
from .safety import SafetyGovernor
from .state import Cmd, Perception, PerceptionStore

MAX_STEP_M = 3.0
MAX_TURN_DEG = 180.0


class Aborted(Exception):
    pass


def _clip(v, lo, hi):
    return max(lo, min(hi, float(v)))


class Skills:
    def __init__(self, loop: ControlLoop, store: PerceptionStore, backend: Backend,
                 governor: SafetyGovernor, vision=None,
                 sim_describe: Optional[Callable[[], str]] = None,
                 abort: Optional[threading.Event] = None, log=print):
        self.loop, self.store, self.backend, self.gov = loop, store, backend, governor
        self.vision, self.sim_describe = vision, sim_describe
        self.abort = abort or threading.Event()
        self.places: dict[str, dict] = {}
        self.log = log

    # -- helpers ---------------------------------------------------------------
    def _run(self, b: Behavior) -> dict:
        if self.abort.is_set():
            raise Aborted()
        self.loop.start_behavior(b)
        while not b.done.wait(0.05):
            if self.abort.is_set():
                self.loop.cancel()
                raise Aborted()
        return b.report()

    def _airborne_check(self) -> Optional[dict]:
        pose = self.backend.pose() or {}
        if pose.get("airborne") is False:
            return {"error": "vehicle is not airborne - call takeoff first"}
        return None

    # -- motion skills ---------------------------------------------------------
    def move(self, forward_m: float = 0.0, right_m: float = 0.0, up_m: float = 0.0,
             speed: float = 0.4) -> dict:
        if (e := self._airborne_check()):
            return e
        f = _clip(forward_m, -MAX_STEP_M, MAX_STEP_M)
        r = _clip(right_m, -MAX_STEP_M, MAX_STEP_M)
        u = _clip(up_m, -MAX_STEP_M, MAX_STEP_M)
        spd = _clip(speed, 0.1, self.gov.limits.max_fwd)
        dist = max(abs(f), abs(r), abs(u))
        if dist < 0.05:
            return {"error": "distance too small"}
        T = dist / spd
        cmd = Cmd(vx=f / T, vy=r / T, vz=-u / T)
        rep = self._run(Behavior("move", lambda p, t: cmd, duration=T + 0.1,
                                 block_timeout=1.5))
        rep["requested"] = {"forward_m": f, "right_m": r, "up_m": u}
        done = max(abs(rep["moved_forward_m"]), abs(rep["moved_right_m"]), abs(rep["moved_up_m"]))
        if rep["status"] == "completed" and done < 0.8 * dist:
            rep["status"] = "stopped_short"
        return rep

    def turn(self, degrees: float) -> dict:
        if (e := self._airborne_check()):
            return e
        deg = _clip(degrees, -MAX_TURN_DEG, MAX_TURN_DEG)
        rate = min(0.6, self.gov.limits.max_yaw)
        T = abs(math.radians(deg)) / rate
        cmd = Cmd(yaw=math.copysign(rate, deg))
        return self._run(Behavior("turn", lambda p, t: cmd, duration=T))

    def hover(self, seconds: float = 2.0) -> dict:
        return self._run(Behavior("hover", lambda p, t: Cmd(), duration=_clip(seconds, 0.1, 15)))

    def explore(self, seconds: float = 10.0, speed: float = 0.5) -> dict:
        """
        Original DroNet behaviour: cruise forward, yaw from the CNN steering,
        speed scaled by (1 - collision), both low-pass filtered as in the DroNet
        paper (alpha = 0.7, beta = 0.5). When forward is blocked the drone keeps
        yawing towards the more open side instead of freezing.
        """
        if (e := self._airborne_check()):
            return e
        L = self.gov.limits
        vmax = _clip(speed, 0.1, L.max_fwd)
        state = {"v": 0.0, "yaw": 0.0}
        alpha, beta = 0.7, 0.5

        def fn(p: Perception, t: float) -> Cmd:
            blocked = (0 < p.depth_mm < L.stop_mm) or p.coll_cnn > L.coll_stop
            if blocked:
                side = p.lateral if abs(p.lateral) > 0.05 else (p.steer or 1.0)
                yaw_target = math.copysign(L.max_yaw * 0.8, side)
            else:
                yaw_target = (p.steer + 0.5 * p.lateral) * L.max_yaw
            state["v"] = (1 - alpha) * state["v"] + alpha * (1 - p.coll_cnn) * vmax
            state["yaw"] = (1 - beta) * state["yaw"] + beta * yaw_target
            return Cmd(vx=0.0 if blocked else state["v"], yaw=state["yaw"])

        return self._run(Behavior("explore", fn, duration=_clip(seconds, 1, 60)))

    def scan(self) -> dict:
        """Rotate 360 deg in 8 steps and report how open each direction is."""
        if (e := self._airborne_check()):
            return e
        readings = []
        for i in range(8):
            time.sleep(0.25)
            p = self.store.get()
            readings.append({"heading_rel_deg": i * 45,
                             "depth_m": None if p.depth_m is None else round(p.depth_m, 2),
                             "dronet_collision": round(p.coll_cnn, 2)})
            if i < 7:
                self.turn(45)
        self.turn(45)                     # back to the original heading
        def score(r):
            return (r["depth_m"] or 0.0) * (1.0 - r["dronet_collision"])
        best = max(readings, key=score)
        h = best["heading_rel_deg"]
        return {"directions": readings,
                "most_open_heading_rel_deg": h if h <= 180 else h - 360,
                "note": "heading is relative to where the drone faced before the scan; "
                        "positive = clockwise (right). Depth is capped by sensor range."}

    # -- perception skills -----------------------------------------------------
    def look(self, question: str = "What do you see?") -> dict:
        p = self.store.get()
        if self.vision is not None and p.frame is not None:
            try:
                return {"answer": self.vision.describe(p.frame, question)}
            except Exception as exc:
                if self.sim_describe is None:
                    return {"error": f"vision model failed: {exc}"}
        if self.sim_describe is not None:
            return {"answer": self.sim_describe(), "note": "simulated vision"}
        return {"error": "no vision model configured (start with --vision-model)"}

    def status(self) -> dict:
        p = self.store.get()
        pose = self.backend.pose() or {}
        return {"perception": p.summary(),
                "pose": {k: (round(v, 2) if isinstance(v, float) else v)
                         for k, v in pose.items()},
                "estop": self.gov.estopped,
                "last_safety_events": self.loop.last_reasons,
                "saved_places": list(self.places)}

    # -- memory ------------------------------------------------------------------
    def remember_place(self, name: str) -> dict:
        pose = self.backend.pose() or {}
        if pose.get("x") is None:
            return {"error": "no position estimate available"}
        self.places[name] = {k: pose[k] for k in ("x", "y", "z_up", "yaw_deg")}
        return {"saved": name, "pose": self.places[name]}

    def go_to_place(self, name: str, speed: float = 0.4) -> dict:
        if name not in self.places:
            return {"error": f"unknown place '{name}'", "known": list(self.places)}
        tgt, pose = self.places[name], self.backend.pose() or {}
        dx, dy = tgt["x"] - pose["x"], tgt["y"] - pose["y"]
        dist = math.hypot(dx, dy)
        bearing = math.degrees(math.atan2(dy, dx))
        rel = (bearing - pose["yaw_deg"] + 180) % 360 - 180
        out = {"distance_m": round(dist, 2), "turn_deg": round(rel, 1)}
        if dist > 0.2:
            out["turn"] = self.turn(rel)
            out["move"] = self.move(forward_m=min(dist, MAX_STEP_M),
                                    up_m=tgt["z_up"] - pose["z_up"], speed=speed)
            if dist > MAX_STEP_M:
                out["note"] = f"moved {MAX_STEP_M} m of {dist:.1f} m; call go_to_place again"
        return out

    # -- vehicle -------------------------------------------------------------------
    def takeoff(self, altitude_m: float = 1.0) -> dict:
        alt = _clip(altitude_m, 0.5, self.gov.limits.max_alt_m)
        msg = self.backend.takeoff(alt)
        if not msg.startswith("REFUSED"):
            deadline = time.time() + 15
            while time.time() < deadline and not self.abort.is_set():
                pose = self.backend.pose() or {}
                if (pose.get("z_up") or 0) >= alt * 0.9:
                    break
                time.sleep(0.2)
        return {"result": msg, "pose": self.backend.pose()}

    def land(self) -> dict:
        self.loop.cancel()
        return {"result": self.backend.land()}
