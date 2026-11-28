"""
Flight controller (runs inside the simulator, plays the role of ArduCopter).

Cascade:  velocity / position setpoint  ->  desired acceleration
          -> thrust vector (tilt-limited) -> desired attitude (geometric SO(3))
          -> body torques + collective thrust  -> first-order motor lag.

Modes (ArduCopter numbering, so pymavlink's mode_string_v10 shows names):
    STABILIZE 0 · GUIDED 4 · LOITER 5 · RTL 6 · LAND 9 · BRAKE 17
GUIDED velocity targets time out after 3 s (like ArduPilot) -> hold position.
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from ..drone.model import DroneSpec
from ..frames import ned_to_flu, wrap_pi

MODES = {"STABILIZE": 0, "GUIDED": 4, "LOITER": 5, "RTL": 6, "LAND": 9, "BRAKE": 17}
MODE_NAMES = {v: k for k, v in MODES.items()}
G = 9.81


@dataclass
class Gains:
    kp_pos: float = 1.2
    kp_vel: float = 2.5
    ki_vel: float = 0.4
    max_acc_xy: float = 4.0
    max_acc_z: float = 3.0
    max_tilt_deg: float = 30.0
    max_speed_xy: float = 3.0
    max_speed_z: float = 1.5
    att_wn: float = 14.0         # attitude natural frequency (rad/s)
    yaw_wn: float = 7.0
    zeta: float = 0.85
    motor_tau: float = 0.03      # s
    vel_timeout_s: float = 3.0


@dataclass
class FCState:
    armed: bool = False
    mode: int = MODES["STABILIZE"]
    landed: bool = True
    home: np.ndarray = field(default_factory=lambda: np.zeros(3))
    pos_sp: Optional[np.ndarray] = None         # world FLU
    vel_sp: Optional[np.ndarray] = None         # world FLU
    yaw_sp: float = 0.0
    yaw_rate_sp: float = 0.0
    vel_sp_time: float = 0.0
    takeoff_alt: Optional[float] = None
    battery_v: float = 14.4
    battery_used_mah: float = 0.0
    status_text: list = field(default_factory=list)


class FlightController:
    def __init__(self, drone: DroneSpec, gains: Optional[Gains] = None):
        self.d, self.g = drone, gains or Gains()
        self.s = FCState()
        self.lock = threading.RLock()
        self._u = np.zeros(4)            # lagged [T, tx, ty, tz]
        self._vi = np.zeros(3)           # velocity integrator
        J = np.array(drone.inertia)
        wn = np.array([self.g.att_wn, self.g.att_wn, self.g.yaw_wn])
        self.kR = J * wn ** 2
        self.kW = 2 * self.g.zeta * wn * J
        self._t_sim = 0.0
        self._land_t = None

    # ------------------------------------------------------------------ commands
    def _say(self, text: str) -> None:
        self.s.status_text.append(text)

    def set_mode(self, mode) -> bool:
        if isinstance(mode, str):
            mode = MODES.get(mode.upper())
        if mode not in MODE_NAMES:
            return False
        with self.lock:
            self.s.mode = mode
            self.s.vel_sp = None
            self.s.pos_sp = None
            self._say(f"Mode {MODE_NAMES[mode]}")
        return True

    def arm(self, arm: bool, force: bool = False) -> tuple[bool, str]:
        with self.lock:
            if arm:
                if not self.s.landed and not force:
                    return False, "Arm: not landed"
                if self.s.battery_v < 10.5 and not force:
                    return False, "Arm: battery low"
                self.s.armed = True
                self._say("Arming motors")
            else:
                if not self.s.landed and not force:
                    return False, "Disarm: in air"
                self.s.armed = False
                self._say("Disarming motors")
        return True, "ok"

    def takeoff(self, alt: float, pos_flu: np.ndarray) -> tuple[bool, str]:
        with self.lock:
            if self.s.mode != MODES["GUIDED"]:
                return False, "Takeoff: mode must be GUIDED"
            if not self.s.armed:
                return False, "Takeoff: not armed"
            self.s.takeoff_alt = max(0.5, min(alt, 50.0))
            self.s.pos_sp = np.array([pos_flu[0], pos_flu[1], self.s.home[2] + self.s.takeoff_alt])
            self.s.vel_sp = None
            self._say(f"Takeoff to {self.s.takeoff_alt:.1f} m")
        return True, "ok"

    def set_velocity_body_frd(self, vx, vy, vz, yaw_rate_ned) -> None:
        """Body FRD velocity (MAV_FRAME_BODY_NED semantics: relative to heading)."""
        with self.lock:
            if self.s.takeoff_alt is not None:      # like ArduCopter: ignored until takeoff done
                return
            self._pending_body = (vx, vy, vz, yaw_rate_ned)
            self.s.vel_sp_time = self._t_sim

    def set_velocity_local_ned(self, vn, ve, vd, yaw_rate_ned) -> None:
        with self.lock:
            if self.s.takeoff_alt is not None:
                return
            self._pending_body = None
            self.s.vel_sp = ned_to_flu([vn, ve, vd])
            self.s.yaw_rate_sp = -yaw_rate_ned
            self.s.pos_sp = None
            self.s.vel_sp_time = self._t_sim

    def set_position_local_ned(self, n, e, d, yaw_ned: Optional[float] = None) -> None:
        with self.lock:
            self.s.pos_sp = self.s.home + ned_to_flu([n, e, d])
            self.s.vel_sp = None
            if yaw_ned is not None:
                self.s.yaw_sp = -yaw_ned
            self.s.vel_sp_time = self._t_sim

    # ------------------------------------------------------------------ control
    def update(self, t: float, dt: float, pos, vel, R, omega_body, landed: bool,
               thrust_now: float) -> np.ndarray:
        """Return actuator command [thrust_N, tau_x, tau_y, tau_z] (body FLU)."""
        g, d = self.g, self.d
        with self.lock:
            self._t_sim = t
            s = self.s
            s.landed = landed
            yaw = math.atan2(R[1, 0], R[0, 0])
            self._battery(dt, thrust_now)

            pending = getattr(self, "_pending_body", None)
            if pending is not None:
                vx, vy, vz, yr = pending
                c, sn = math.cos(yaw), math.sin(yaw)
                fwd = np.array([vx, -vy, -vz])           # FRD -> FLU body
                s.vel_sp = np.array([c * fwd[0] - sn * fwd[1], sn * fwd[0] + c * fwd[1], fwd[2]])
                s.yaw_rate_sp = -yr
                s.pos_sp = None
                self._pending_body = None

            if not s.armed:
                self._vi[:] = 0
                self._u[:] = 0
                s.yaw_sp = yaw
                return self._u.copy()

            mode = MODE_NAMES.get(s.mode, "STABILIZE")
            if mode == "GUIDED" and s.vel_sp is not None and t - s.vel_sp_time > g.vel_timeout_s:
                s.vel_sp, s.yaw_rate_sp = None, 0.0           # stale target -> hold
            if mode in ("LOITER", "BRAKE", "STABILIZE") or (mode == "GUIDED" and s.vel_sp is None
                                                            and s.pos_sp is None):
                if s.pos_sp is None:
                    s.pos_sp = pos.copy() if not landed else None
                s.vel_sp, s.yaw_rate_sp = None, 0.0
            if mode == "RTL":
                tgt = np.array([s.home[0], s.home[1], max(pos[2], s.home[2] + 1.5)])
                if np.linalg.norm(tgt[:2] - pos[:2]) < 0.3:
                    self.set_mode("LAND")
                    mode = "LAND"
                else:
                    s.pos_sp, s.vel_sp = tgt, None
            if mode == "LAND":
                s.pos_sp = None
                s.vel_sp = np.array([0.0, 0.0, -0.5 if pos[2] - s.home[2] > 1.0 else -0.3])
                s.yaw_rate_sp = 0.0
                if landed:
                    self._land_t = self._land_t or t
                    if t - self._land_t > 1.0:
                        s.armed = False
                        self._land_t = None
                        self._say("Landed, disarming")
                        self._u[:] = 0
                        return self._u.copy()
                else:
                    self._land_t = None

            # on the ground, armed, no climb request -> idle spin
            climbing = (s.vel_sp is not None and s.vel_sp[2] > 0.05) or \
                       (s.pos_sp is not None and s.pos_sp[2] > pos[2] + 0.05)
            if landed and not climbing:
                self._vi[:] = 0
                s.yaw_sp = yaw
                return self._lag(np.array([0.1 * d.mass * G, 0, 0, 0]), dt)

            # ---- outer loop: desired velocity ---------------------------------
            if s.pos_sp is not None:
                v_des = g.kp_pos * (s.pos_sp - pos)
                if s.takeoff_alt is not None and abs(s.pos_sp[2] - pos[2]) < 0.15:
                    s.takeoff_alt = None
            else:
                v_des = s.vel_sp.copy() if s.vel_sp is not None else np.zeros(3)
            sp_xy = np.linalg.norm(v_des[:2])
            if sp_xy > g.max_speed_xy:
                v_des[:2] *= g.max_speed_xy / sp_xy
            v_des[2] = float(np.clip(v_des[2], -g.max_speed_z, g.max_speed_z))
            if s.mode == MODES["GUIDED"] and s.vel_sp is not None:
                s.pos_sp = None

            # ---- velocity -> acceleration -------------------------------------
            ev = v_des - vel
            self._vi = np.clip(self._vi + ev * dt, -1.0, 1.0)
            a = g.kp_vel * ev + g.ki_vel * self._vi
            axy = np.linalg.norm(a[:2])
            if axy > g.max_acc_xy:
                a[:2] *= g.max_acc_xy / axy
            a[2] = float(np.clip(a[2], -g.max_acc_z, g.max_acc_z))

            # ---- thrust vector with tilt limit --------------------------------
            f = d.mass * (a + np.array([0, 0, G]))
            f[2] = max(f[2], 0.2 * d.mass * G)
            tilt_max = math.tan(math.radians(g.max_tilt_deg))
            fxy = np.linalg.norm(f[:2])
            if fxy > f[2] * tilt_max:
                f[:2] *= f[2] * tilt_max / fxy
            zb_d = f / np.linalg.norm(f)

            # ---- yaw setpoint -------------------------------------------------
            s.yaw_sp = wrap_pi(s.yaw_sp + s.yaw_rate_sp * dt)
            if abs(wrap_pi(s.yaw_sp - yaw)) > 0.6:             # don't wind up
                s.yaw_sp = wrap_pi(yaw + math.copysign(0.6, wrap_pi(s.yaw_sp - yaw)))
            xc = np.array([math.cos(s.yaw_sp), math.sin(s.yaw_sp), 0.0])
            yb_d = np.cross(zb_d, xc)
            yb_d /= np.linalg.norm(yb_d)
            xb_d = np.cross(yb_d, zb_d)
            Rd = np.column_stack([xb_d, yb_d, zb_d])

            # ---- attitude (Lee et al. geometric control) ----------------------
            eR_m = 0.5 * (Rd.T @ R - R.T @ Rd)
            eR = np.array([eR_m[2, 1], eR_m[0, 2], eR_m[1, 0]])
            w_d = np.array([0.0, 0.0, s.yaw_rate_sp])
            eW = omega_body - R.T @ Rd @ w_d
            tau = -self.kR * eR - self.kW * eW
            T = float(f @ R[:, 2])
            return self._lag(np.array([T, *tau]), dt)

    def _lag(self, u: np.ndarray, dt: float) -> np.ndarray:
        d = self.d
        u = np.array([np.clip(u[0], 0, d.max_thrust),
                      np.clip(u[1], -d.max_torque_rp, d.max_torque_rp),
                      np.clip(u[2], -d.max_torque_rp, d.max_torque_rp),
                      np.clip(u[3], -d.max_torque_yaw, d.max_torque_yaw)])
        k = min(1.0, dt / self.g.motor_tau)
        self._u += k * (u - self._u)
        return self._u.copy()

    def _battery(self, dt: float, thrust: float) -> None:
        """4S LiFePO4: flat 3.2-3.3 V/cell plateau, current ~ thrust^1.5."""
        s, d = self.s, self.d
        amps = 0.5 + (0.0 if not s.armed else 9.0 * (thrust / (d.mass * G)) ** 1.5)
        s.battery_used_mah += amps * dt / 3.6
        soc = max(0.0, 1.0 - s.battery_used_mah / d.battery_mah)
        if soc > 0.9:
            cell = 3.30 + (soc - 0.9) * 3.0
        elif soc > 0.1:
            cell = 3.20 + (soc - 0.1) * 0.125
        else:
            cell = 2.6 + soc * 6.0
        s.battery_v = d.battery_cells * cell - 0.02 * amps

    @property
    def soc(self) -> float:
        return max(0.0, 1.0 - self.s.battery_used_mah / self.d.battery_mah)
