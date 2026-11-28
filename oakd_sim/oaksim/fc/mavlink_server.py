"""
MAVLink endpoint of the simulated flight controller.

Speaks enough ArduCopter dialect for:
  * your companion code  (run_dronet_oak.py --mavlink, run_agent.py --mavlink-url)
  * Mission Planner / QGroundControl as a GCS (map, HUD, modes, arm, takeoff)

Each endpoint is a TCP server (pymavlink `tcpin`) that accepts one client at a
time and re-accepts after a disconnect. Default ports mirror ArduPilot SITL:
    5760  GCS (Mission Planner)        5763  companion computer
"""

from __future__ import annotations

import math
import threading
import time
from typing import Callable

import numpy as np

from .controller import MODES, MODE_NAMES, FlightController

# fake GPS origin for the map in Mission Planner (Dhaka)
HOME_LAT, HOME_LON, HOME_ALT = 23.7808, 90.4070, 10.0
_M_PER_DEG_LAT = 111_320.0


class MavlinkEndpoint(threading.Thread):
    def __init__(self, port: int, fc: FlightController, telemetry: Callable[[], dict],
                 name: str = "mavlink", host: str = "127.0.0.1", rate_hz: float = 10.0, log=print):
        super().__init__(daemon=True, name=f"{name}:{port}")
        from pymavlink import mavutil
        self.mavutil = mavutil
        self.m = mavutil.mavlink
        self.port, self.fc, self.telemetry = port, fc, telemetry
        self.dt = 1.0 / rate_hz
        self.log = log
        self.conn = mavutil.mavlink_connection(f"tcpin:{host}:{port}", source_system=1,
                                               source_component=1, autoreconnect=True)
        self._halt = threading.Event()
        self._t0 = time.time()
        self._status_sent = 0
        self.rx_count = 0

    def stop(self) -> None:
        self._halt.set()
        try:
            self.conn.close()
        except Exception:
            pass

    # ------------------------------------------------------------------ helpers
    def _boot_ms(self) -> int:
        return int((time.time() - self._t0) * 1000) & 0xFFFFFFFF

    def _ack(self, cmd: int, ok: bool) -> None:
        r = self.m.MAV_RESULT_ACCEPTED if ok else self.m.MAV_RESULT_FAILED
        self.conn.mav.command_ack_send(cmd, r)

    def _send(self, fn, *args) -> None:
        try:
            fn(*args)
        except (OSError, AttributeError):
            pass

    # ------------------------------------------------------------------ outbound
    def _publish(self) -> None:
        m, T = self.m, self.telemetry()
        fc = self.fc
        base = m.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED | m.MAV_MODE_FLAG_GUIDED_ENABLED \
            | m.MAV_MODE_FLAG_STABILIZE_ENABLED
        if T["armed"]:
            base |= m.MAV_MODE_FLAG_SAFETY_ARMED
        state = m.MAV_STATE_ACTIVE if T["armed"] else m.MAV_STATE_STANDBY
        mav = self.conn.mav
        self._send(mav.heartbeat_send, m.MAV_TYPE_QUADROTOR, m.MAV_AUTOPILOT_ARDUPILOTMEGA,
                   base, T["mode"], state)
        ms = self._boot_ms()
        p, v = T["pos_ned"], T["vel_ned"]
        self._send(mav.local_position_ned_send, ms, *[float(x) for x in p], *[float(x) for x in v])
        r = T["rates_frd"]
        self._send(mav.attitude_send, ms, T["roll"], T["pitch"], T["yaw"], *[float(x) for x in r])
        lat = HOME_LAT + p[0] / _M_PER_DEG_LAT
        lon = HOME_LON + p[1] / (_M_PER_DEG_LAT * math.cos(math.radians(HOME_LAT)))
        hdg = int((math.degrees(T["yaw"]) % 360) * 100)
        self._send(mav.global_position_int_send, ms, int(lat * 1e7), int(lon * 1e7),
                   int((HOME_ALT - p[2]) * 1000), int(-p[2] * 1000),
                   int(v[0] * 100), int(v[1] * 100), int(v[2] * 100), hdg)
        self._send(mav.gps_raw_int_send, ms * 1000, 3, int(lat * 1e7), int(lon * 1e7),
                   int((HOME_ALT - p[2]) * 1000), 80, 120, int(np.linalg.norm(v[:2]) * 100),
                   65535, 14)
        self._send(mav.vfr_hud_send, float(np.linalg.norm(v[:2])), float(np.linalg.norm(v[:2])),
                   int(math.degrees(T["yaw"]) % 360), 50 if T["armed"] else 0,
                   float(-p[2]), float(-v[2]))
        sens = m.MAV_SYS_STATUS_SENSOR_3D_GYRO | m.MAV_SYS_STATUS_SENSOR_3D_ACCEL
        self._send(mav.sys_status_send, sens, sens, sens, 300, int(T["battery_v"] * 1000), -1,
                   int(T["soc"] * 100), 0, 0, 0, 0, 0, 0)
        while self._status_sent < len(fc.s.status_text):
            txt = fc.s.status_text[self._status_sent][:50]
            self._send(mav.statustext_send, m.MAV_SEVERITY_INFO, txt.encode())
            self._status_sent += 1

    # ------------------------------------------------------------------ inbound
    def _on_msg(self, msg) -> None:
        m, fc = self.m, self.fc
        t = msg.get_type()
        self.rx_count += 1
        if t == "SET_POSITION_TARGET_LOCAL_NED":
            mask = msg.type_mask
            vel_used = not (mask & m.POSITION_TARGET_TYPEMASK_VX_IGNORE)
            pos_used = not (mask & m.POSITION_TARGET_TYPEMASK_X_IGNORE)
            yaw_rate = 0.0 if mask & m.POSITION_TARGET_TYPEMASK_YAW_RATE_IGNORE else msg.yaw_rate
            if fc.s.mode != MODES["GUIDED"]:
                return
            body = msg.coordinate_frame in (m.MAV_FRAME_BODY_NED, m.MAV_FRAME_BODY_OFFSET_NED,
                                            m.MAV_FRAME_BODY_FRD)
            if vel_used:
                if body:
                    fc.set_velocity_body_frd(msg.vx, msg.vy, msg.vz, yaw_rate)
                else:
                    fc.set_velocity_local_ned(msg.vx, msg.vy, msg.vz, yaw_rate)
            elif pos_used and not body:
                yaw = None if mask & m.POSITION_TARGET_TYPEMASK_YAW_IGNORE else msg.yaw
                fc.set_position_local_ned(msg.x, msg.y, msg.z, yaw)
        elif t == "SET_MODE":
            fc.set_mode(int(msg.custom_mode))
        elif t == "COMMAND_LONG":
            c = msg.command
            if c == m.MAV_CMD_DO_SET_MODE:
                self._ack(c, fc.set_mode(int(msg.param2)))
            elif c == m.MAV_CMD_COMPONENT_ARM_DISARM:
                ok, why = fc.arm(msg.param1 > 0.5, force=abs(msg.param2 - 21196) < 1)
                if not ok:
                    fc._say(why)
                self._ack(c, ok)
            elif c == m.MAV_CMD_NAV_TAKEOFF:
                from ..frames import ned_to_flu
                T = self.telemetry()
                pos = fc.s.home + ned_to_flu(T["pos_ned"])
                ok, why = fc.takeoff(msg.param7, pos)
                if not ok:
                    fc._say(why)
                self._ack(c, ok)
            elif c == m.MAV_CMD_NAV_LAND:
                self._ack(c, fc.set_mode("LAND"))
            elif c == m.MAV_CMD_NAV_RETURN_TO_LAUNCH:
                self._ack(c, fc.set_mode("RTL"))
            elif c in (m.MAV_CMD_SET_MESSAGE_INTERVAL, m.MAV_CMD_REQUEST_MESSAGE,
                       m.MAV_CMD_REQUEST_AUTOPILOT_CAPABILITIES):
                self._ack(c, True)
            else:
                self._ack(c, False)
        elif t in ("PARAM_REQUEST_LIST",):
            self._send(self.conn.mav.param_value_send, b"SYSID_THISMAV", 1.0,
                       m.MAV_PARAM_TYPE_REAL32, 1, 0)
        elif t == "MISSION_REQUEST_LIST":
            self._send(self.conn.mav.mission_count_send, msg.get_srcSystem(), msg.get_srcComponent(), 0)

    # ------------------------------------------------------------------ loop
    def run(self) -> None:
        next_pub = 0.0
        while not self._halt.is_set():
            try:
                msg = self.conn.recv_match(blocking=True, timeout=0.02)
            except Exception:
                msg = None
                time.sleep(0.05)
            if msg is not None and msg.get_type() != "BAD_DATA":
                try:
                    self._on_msg(msg)
                except Exception as exc:
                    self.log(f"[mavlink:{self.port}] handler error: {exc}")
            now = time.time()
            if now >= next_pub:
                try:
                    self._publish()
                except Exception:
                    pass
                next_pub = now + self.dt
