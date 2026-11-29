"""
SimCore: MuJoCo physics + flight controller + OAK-D Lite rig in one object.

    core = SimCore.from_scenario(Scenario.load("worlds/room.yaml"))
    core.step_realtime()            # or core.step(seconds)
    bundle = core.oak.capture()     # left / right / GT depth / rgb / imu
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Optional

import mujoco
import numpy as np

from ..drone.model import DroneSpec
from ..fc.controller import FlightController, Gains
from ..frames import euler_from_mat, flu_to_ned
from ..oak.camera import OakRig
from ..oak.spec import OakSpec
from ..world.generator import Scenario, build_world

DRONE_GEOMS = ("frame", "arm0", "arm1", "arm2", "arm3", "prop0", "prop1", "prop2", "prop3",
               "skid_l", "skid_r", "oak_case")


class SimCore:
    def __init__(self, xml: str, info: dict, drone: Optional[DroneSpec] = None,
                 oak: Optional[OakSpec] = None, gains: Optional[Gains] = None,
                 render: bool = True, wind: float = 0.0, seed: int = 0):
        self.drone, self.oak_spec = drone or DroneSpec(), oak or OakSpec()
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        self.info = info
        self.fc = FlightController(self.drone, gains)
        self.rng = np.random.default_rng(seed)
        m = self.model
        self.body_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "drone")
        self.drone_geoms = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n) for n in DRONE_GEOMS}
        self.floor_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self.skids = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n) for n in ("skid_l", "skid_r")}
        self.accel_adr = m.sensor_adr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, "accel")]
        self.gyro_adr = m.sensor_adr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, "gyro")]
        mujoco.mj_forward(m, self.data)
        self.fc.s.home = self.pos.copy()
        self.fc.s.home[2] = 0.0
        self.fc.s.yaw_sp = self.yaw
        self.wind_std = wind
        self._wind = np.zeros(3)
        self.collisions: list[dict] = []
        self.contact_time = 0.0
        self._last_hit_t = -1.0
        self.oak = OakRig(self.model, self.data, self.oak_spec, self.rng) if render else None
        if self.oak is not None:
            self.oak.fog = bool(info.get("scenario", {}).get("fog"))
        self.ctrl_dt = 0.004                # FC at 250 Hz
        import threading
        self._tlock = threading.Lock()
        self._telem = None
        self._next_telem = 0.0
        import collections
        self.imu_rate = 200.0
        self._next_imu = 0.0
        self._imu_buf = collections.deque(maxlen=4000)   # (t, accel_flu, gyro_flu)
        self._next_ctrl = 0.0
        self._wall_t0 = None
        self._sim_t0 = 0.0

    @classmethod
    def from_scenario(cls, sc: Scenario, base_dir: Optional[Path] = None, **kw) -> "SimCore":
        xml, info = build_world(sc, kw.get("drone"), kw.get("oak"), base_dir=base_dir)
        return cls(xml, info, seed=sc.seed, **kw)

    # ------------------------------------------------------------------ state
    @property
    def t(self) -> float:
        return float(self.data.time)

    @property
    def pos(self) -> np.ndarray:
        return self.data.xpos[self.body_id].copy()

    @property
    def R(self) -> np.ndarray:
        return self.data.xmat[self.body_id].reshape(3, 3).copy()

    @property
    def vel(self) -> np.ndarray:                 # world-frame linear velocity
        return self.data.qvel[0:3].copy()

    @property
    def omega_body(self) -> np.ndarray:          # body-frame angular velocity
        return self.data.qvel[3:6].copy()

    @property
    def yaw(self) -> float:
        R = self.R
        return math.atan2(R[1, 0], R[0, 0])

    def landed(self) -> bool:
        if self.pos[2] > 0.12:
            return False
        for c in self.data.contact[: self.data.ncon]:
            if (c.geom1 in self.skids) or (c.geom2 in self.skids):
                return True
        return self.pos[2] < 0.065

    def telemetry(self) -> dict:
        """Thread-safe snapshot (refreshed at 50 Hz by the physics loop)."""
        with self._tlock:
            if self._telem is None:
                self._telem = self._compute_telemetry()
            return dict(self._telem)

    def _compute_telemetry(self) -> dict:
        """Everything the MAVLink server publishes, in NED."""
        roll, pitch, yaw = euler_from_mat(self.R)
        p_ned = flu_to_ned(self.pos - self.fc.s.home)
        v_ned = flu_to_ned(self.vel)
        w = self.omega_body
        return {"t": self.t, "pos_ned": p_ned, "vel_ned": v_ned,
                "roll": roll, "pitch": -pitch, "yaw": -yaw,
                "rates_frd": np.array([w[0], -w[1], -w[2]]),
                "armed": self.fc.s.armed, "mode": self.fc.s.mode, "landed": self.landed(),
                "battery_v": self.fc.s.battery_v, "soc": self.fc.soc,
                "accel": self.data.sensordata[self.accel_adr:self.accel_adr + 3].copy(),
                "gyro": self.data.sensordata[self.gyro_adr:self.gyro_adr + 3].copy()}

    # ------------------------------------------------------------------ stepping
    def _check_collisions(self) -> None:
        for c in self.data.contact[: self.data.ncon]:
            g1, g2 = c.geom1, c.geom2
            if (g1 in self.drone_geoms) == (g2 in self.drone_geoms):
                continue
            other = g2 if g1 in self.drone_geoms else g1
            mine = g1 if g1 in self.drone_geoms else g2
            if other == self.floor_id and mine in self.skids:
                continue
            # one event per impact: continuous contact (scraping / resting against something)
            # only adds to contact_time
            same = other == getattr(self, "_last_hit_geom", None)
            if self.t - self._last_hit_t < 1.0 and same or self.t - self._last_hit_t < 0.3:
                self.contact_time += self.t - self._last_hit_t
                self._last_hit_t = self.t
                return
            self._last_hit_t = self.t
            self._last_hit_geom = other
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, other) or "?"
            self.collisions.append({"t": round(self.t, 2), "with": name,
                                    "pos": [round(v, 2) for v in self.pos],
                                    "speed": round(float(np.linalg.norm(self.vel)), 2)})
            self.fc._say(f"COLLISION with {name}")
            return

    def step(self, seconds: float) -> None:
        m, d = self.model, self.data
        n = max(1, int(round(seconds / m.opt.timestep)))
        for _ in range(n):
            if d.time >= self._next_ctrl:
                thrust_now = float(d.ctrl[0])
                u = self.fc.update(d.time, self.ctrl_dt, self.pos, self.vel, self.R,
                                   self.omega_body, self.landed(), thrust_now)
                d.ctrl[:4] = u
                self._next_ctrl = d.time + self.ctrl_dt
                # aerodynamic drag + gusty wind (world frame)
                if self.wind_std > 0:
                    self._wind += (-0.5 * self._wind * self.ctrl_dt
                                   + self.wind_std * math.sqrt(self.ctrl_dt) * self.rng.normal(size=3))
                    self._wind[2] *= 0.3
                rel = self.vel - self._wind
                d.xfrc_applied[self.body_id, :3] = -self.drone.drag_lin * rel
            mujoco.mj_step(m, d)
            if d.ncon:
                self._check_collisions()
            if d.time >= self._next_telem:
                snap = self._compute_telemetry()
                with self._tlock:
                    self._telem = snap
                self._next_telem = d.time + 0.02
            if d.time >= self._next_imu:
                a = d.sensordata[self.accel_adr:self.accel_adr + 3] + self.rng.normal(0, 0.03, 3)
                g = d.sensordata[self.gyro_adr:self.gyro_adr + 3] + self.rng.normal(0, 0.002, 3)
                self._imu_buf.append((float(d.time), a.tolist(), g.tolist()))
                self._next_imu = max(self._next_imu + 1.0 / self.imu_rate, d.time)

    def step_realtime(self, max_chunk: float = 0.05) -> float:
        """Advance sim time to match wall-clock; returns real-time factor."""
        now = time.perf_counter()
        if self._wall_t0 is None:
            self._wall_t0, self._sim_t0 = now, self.t
        target = self._sim_t0 + (now - self._wall_t0)
        lag = target - self.t
        if lag > 0.5:                               # can't keep up: slip the clock
            self._wall_t0 += lag - max_chunk
            lag = max_chunk
        if lag > 0:
            self.step(min(lag, max_chunk))
        elapsed = now - self._wall_t0
        return (self.t - self._sim_t0) / elapsed if elapsed > 0 else 1.0

    def pop_imu(self) -> list:
        """IMU samples since the last call: [(t, accel_flu[3], gyro_flu[3]), ...] in the body frame."""
        out = list(self._imu_buf)
        self._imu_buf.clear()
        return out

    def nearest_obstacle(self) -> float:
        """Ground-truth clearance from drone centre to the closest non-drone geom (m)."""
        best = math.inf
        p = self.pos
        for o in self.info["objects"]:
            if o["radius"] > 0:
                dx = math.hypot(o["pos"][0] - p[0], o["pos"][1] - p[1]) - o["radius"]
                best = min(best, dx)
        return best
