"""
Vehicle backends.

    SimBackend      kinematic point-mass drone (also used as "dry-run" when the
                    real camera is connected but no flight controller is)
    MavlinkBackend  ArduPilot / PX4 over MAVLink (GUIDED mode velocity control)

All backends receive BODY-frame velocity setpoints (vx fwd, vy right, vz down,
yaw rate) and expose pose() as a dict:
    {x, y: metres north/east of home, z_up: metres above home,
     yaw_deg, airborne, armed, mode, source}
"""

from __future__ import annotations

import math
import threading
import time
from typing import Optional

from .state import Cmd


class Backend:
    name = "base"

    def send(self, cmd: Cmd) -> None: ...
    def pose(self) -> Optional[dict]: return None
    def takeoff(self, alt_m: float) -> str: return "takeoff not supported"
    def land(self) -> str: return "land not supported"
    def close(self) -> None: ...


# ---------------------------------------------------------------------------
class SimBackend(Backend):
    """First-order kinematic drone. Integrates the commanded body velocity."""

    def __init__(self, name: str = "sim", airborne: bool = False,
                 x: float = 0.0, y: float = 0.0, yaw_deg: float = 0.0):
        self.name = name
        self._lock = threading.Lock()
        self.x, self.y = x, y
        self.z_up = 1.0 if airborne else 0.0
        self.yaw = math.radians(yaw_deg)
        self.airborne = airborne
        self._t = time.time()
        self._target_alt: Optional[float] = None

    def send(self, cmd: Cmd) -> None:
        with self._lock:
            now = time.time()
            dt = min(now - self._t, 0.5)
            self._t = now
            if not self.airborne:
                return
            if self._target_alt is not None:            # climbing to takeoff alt
                step = 0.5 * dt
                self.z_up = min(self._target_alt, self.z_up + step)
                if self.z_up >= self._target_alt:
                    self._target_alt = None
                return
            c, s = math.cos(self.yaw), math.sin(self.yaw)
            self.x += (cmd.vx * c - cmd.vy * s) * dt
            self.y += (cmd.vx * s + cmd.vy * c) * dt
            self.z_up = max(0.0, self.z_up - cmd.vz * dt)
            self.yaw = (self.yaw + cmd.yaw * dt + math.pi) % (2 * math.pi) - math.pi

    def pose(self) -> dict:
        with self._lock:
            return {"x": round(self.x, 3), "y": round(self.y, 3),
                    "z_up": round(self.z_up, 3),
                    "yaw_deg": round(math.degrees(self.yaw), 1),
                    "airborne": self.airborne, "armed": self.airborne,
                    "mode": "GUIDED", "source": self.name}

    def takeoff(self, alt_m: float) -> str:
        with self._lock:
            self.airborne = True
            self._target_alt = alt_m
        return f"{self.name}: taking off to {alt_m:.1f} m"

    def land(self) -> str:
        with self._lock:
            self.airborne = False
            self.z_up = 0.0
            self._target_alt = None
        return f"{self.name}: landed"


# ---------------------------------------------------------------------------
class MavlinkBackend(Backend):
    """
    Velocity control through SET_POSITION_TARGET_LOCAL_NED in MAV_FRAME_BODY_NED
    (same message and type_mask as run_dronet_oak.MavlinkBridge).
    The vehicle must be in GUIDED mode. ArduPilot drops a velocity target after
    ~3 s without updates; the ControlLoop streams setpoints at 10 Hz, so the
    drone holds position while the LLM is thinking.
    """
    name = "mavlink"
    HB_INTERVAL = 1.0

    def __init__(self, url: str, allow_takeoff: bool = False):
        from pymavlink import mavutil      # imported lazily: optional dep
        self._mavutil = mavutil
        self.url = url
        self.allow_takeoff = allow_takeoff
        self._lock = threading.Lock()
        self._last_hb = 0.0
        self._state = {"x": None, "y": None, "z_up": None, "yaw_deg": None,
                       "airborne": None, "armed": None, "mode": None,
                       "battery_v": None, "source": "fc"}
        m = mavutil.mavlink
        self._mask = (m.POSITION_TARGET_TYPEMASK_X_IGNORE | m.POSITION_TARGET_TYPEMASK_Y_IGNORE
                      | m.POSITION_TARGET_TYPEMASK_Z_IGNORE | m.POSITION_TARGET_TYPEMASK_AX_IGNORE
                      | m.POSITION_TARGET_TYPEMASK_AY_IGNORE | m.POSITION_TARGET_TYPEMASK_AZ_IGNORE
                      | m.POSITION_TARGET_TYPEMASK_YAW_IGNORE)
        print(f"MAVLink     : connecting to {url} ...")
        self.conn = mavutil.mavlink_connection(url, source_system=255, source_component=0)
        if self.conn.wait_heartbeat(timeout=10) is None:
            raise ConnectionError(f"no heartbeat from {url}")
        print(f"MAVLink     : heartbeat from system {self.conn.target_system}")
        for msg_id in (32, 30, 1):      # LOCAL_POSITION_NED, ATTITUDE, SYS_STATUS @ 10/10/2 Hz
            self._request_interval(msg_id, 100_000 if msg_id != 1 else 500_000)

    def _request_interval(self, msg_id: int, interval_us: int) -> None:
        m = self._mavutil.mavlink
        self.conn.mav.command_long_send(self.conn.target_system, self.conn.target_component,
                                        m.MAV_CMD_SET_MESSAGE_INTERVAL, 0,
                                        msg_id, interval_us, 0, 0, 0, 0, 0)

    def _poll(self) -> None:
        while True:
            msg = self.conn.recv_match(blocking=False)
            if msg is None:
                return
            t = msg.get_type()
            if t == "LOCAL_POSITION_NED":
                self._state.update(x=msg.x, y=msg.y, z_up=-msg.z)
            elif t == "ATTITUDE":
                self._state["yaw_deg"] = math.degrees(msg.yaw)
            elif t == "HEARTBEAT" and msg.type not in (6,):   # ignore GCS heartbeats
                armed = bool(msg.base_mode & self._mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED)
                self._state["armed"] = armed
                self._state["mode"] = self._mavutil.mode_string_v10(msg)
            elif t == "SYS_STATUS" and msg.voltage_battery > 0:
                self._state["battery_v"] = msg.voltage_battery / 1000.0
        # (unreachable)

    def send(self, cmd: Cmd) -> None:
        with self._lock:
            now = time.time()
            m = self._mavutil.mavlink
            if now - self._last_hb >= self.HB_INTERVAL:
                self.conn.mav.heartbeat_send(m.MAV_TYPE_GCS, m.MAV_AUTOPILOT_INVALID, 0, 0, 0)
                self._last_hb = now
            self.conn.mav.set_position_target_local_ned_send(
                int((now % 1e6) * 1000), self.conn.target_system, self.conn.target_component,
                m.MAV_FRAME_BODY_NED, self._mask,
                0, 0, 0, cmd.vx, cmd.vy, cmd.vz, 0, 0, 0, 0.0, cmd.yaw)
            self._poll()

    def pose(self) -> dict:
        with self._lock:
            s = dict(self._state)
        s["airborne"] = bool(s["armed"]) and (s["z_up"] or 0) > 0.3
        return s

    def takeoff(self, alt_m: float) -> str:
        if not self.allow_takeoff:
            return ("REFUSED: autonomous takeoff is disabled. Ask the pilot to take off "
                    "manually (or restart with --allow-takeoff).")
        with self._lock:
            m = self._mavutil.mavlink
            self.conn.set_mode("GUIDED")
            self.conn.arducopter_arm()
            self.conn.motors_armed_wait()
            self.conn.mav.command_long_send(self.conn.target_system, self.conn.target_component,
                                            m.MAV_CMD_NAV_TAKEOFF, 0, 0, 0, 0, 0, 0, 0, alt_m)
        return f"takeoff to {alt_m:.1f} m commanded"

    def land(self) -> str:
        with self._lock:
            try:
                self.conn.set_mode("LAND")
            except Exception:
                m = self._mavutil.mavlink
                self.conn.mav.command_long_send(self.conn.target_system, self.conn.target_component,
                                                m.MAV_CMD_NAV_LAND, 0, 0, 0, 0, 0, 0, 0, 0)
        return "LAND mode commanded"

    def close(self) -> None:
        try:
            self.conn.close()
        except Exception:
            pass
