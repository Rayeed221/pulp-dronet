"""
ControlLoop: a 10 Hz thread that owns the backend.

Skills install a *behavior* - a function (perception, elapsed_s) -> Cmd - for a
fixed duration. Every tick the loop evaluates the behavior, runs the result
through the SafetyGovernor and sends it. With no behavior active it streams a
hover setpoint, so the vehicle holds still while the LLM is thinking.
"""

from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

from .backends import Backend
from .safety import SafetyGovernor
from .state import Cmd, Perception, PerceptionStore

BehaviorFn = Callable[[Perception, float], Optional[Cmd]]


@dataclass
class Behavior:
    name: str
    fn: BehaviorFn
    duration: float
    block_timeout: Optional[float] = None    # end early if forward stays blocked
    done: threading.Event = field(default_factory=threading.Event)
    status: str = "running"                  # running | completed | blocked | cancelled
    # dead-reckoned motion actually executed (after the safety filter)
    forward_m: float = 0.0
    right_m: float = 0.0
    up_m: float = 0.0
    yaw_rad: float = 0.0
    reasons: list = field(default_factory=list)
    _blocked_for: float = 0.0
    _t0: Optional[float] = None

    def report(self) -> dict:
        import math
        return {"behavior": self.name, "status": self.status,
                "moved_forward_m": round(self.forward_m, 2),
                "moved_right_m": round(self.right_m, 2),
                "moved_up_m": round(self.up_m, 2),
                "turned_deg": round(math.degrees(self.yaw_rad), 1),
                "safety_events": self.reasons[-5:]}


class ControlLoop(threading.Thread):
    def __init__(self, backend: Backend, store: PerceptionStore,
                 governor: SafetyGovernor, rate_hz: float = 10.0):
        super().__init__(daemon=True, name="control-loop")
        self.backend, self.store, self.governor = backend, store, governor
        self.dt = 1.0 / rate_hz
        self._lock = threading.Lock()
        self._behavior: Optional[Behavior] = None
        self._stop = threading.Event()
        self.last_cmd = Cmd()
        self.last_reasons: list[str] = []

    # -- API used by skills -------------------------------------------------
    def start_behavior(self, b: Behavior) -> Behavior:
        with self._lock:
            if self._behavior and not self._behavior.done.is_set():
                self._finish(self._behavior, "cancelled")
            self._behavior = b
        return b

    def cancel(self) -> None:
        with self._lock:
            if self._behavior and not self._behavior.done.is_set():
                self._finish(self._behavior, "cancelled")
            self._behavior = None

    def shutdown(self) -> None:
        self.cancel()
        self._stop.set()

    @staticmethod
    def _finish(b: Behavior, status: str) -> None:
        b.status = status
        b.done.set()

    # -- loop -----------------------------------------------------------------
    def run(self) -> None:
        t_last = time.time()
        while not self._stop.is_set():
            t0 = time.time()
            dt = t0 - t_last
            t_last = t0
            p = self.store.get()
            pose = self.backend.pose()

            with self._lock:
                b = self._behavior
                raw = Cmd()
                if b is not None and not b.done.is_set():
                    if b._t0 is None:
                        b._t0 = t0
                    elapsed = t0 - b._t0
                    if elapsed >= b.duration - 0.5 * self.dt:
                        self._finish(b, "completed")
                    else:
                        out = b.fn(p, elapsed)
                        if out is None:
                            self._finish(b, "completed")
                        else:
                            raw = out

                safe, reasons = self.governor.filter(raw, p, pose)

                if b is not None and not b.done.is_set():
                    for r in reasons:          # keep one (latest) entry per kind
                        key = re.sub(r"[-\d.]+", "#", r)
                        b.reasons = [x for x in b.reasons
                                     if re.sub(r"[-\d.]+", "#", x) != key] + [r]
                    b.forward_m += safe.vx * dt
                    b.right_m += safe.vy * dt
                    b.up_m += -safe.vz * dt
                    b.yaw_rad += safe.yaw * dt
                    if b.block_timeout is not None and raw.vx > 0 and safe.vx <= 0.01:
                        b._blocked_for += dt
                        if b._blocked_for >= b.block_timeout:
                            self._finish(b, "blocked")
                    else:
                        b._blocked_for = 0.0

            try:
                self.backend.send(safe)
            except Exception as exc:          # never let comms kill the loop
                reasons = reasons + [f"backend error: {exc}"]
            self.last_cmd, self.last_reasons = safe, reasons
            self._stop.wait(max(0.0, self.dt - (time.time() - t0)))
        try:
            self.backend.send(Cmd())
        except Exception:
            pass
