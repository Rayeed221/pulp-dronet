#-----------------------------------------------------------------------------#
# File:    vlm/crazyflie_link.py                                              #
# Radio link to the Crazyflie (cflib):                                        #
#   - read the on-board PULP-Dronet outputs (log group DRONET_LOG)            #
#   - send the VLM co-pilot inputs (param group VLM, see app_dronet.c)        #
#   - start / land (param START_STOP.fly)                                     #
#   - or, without the patched firmware, only scale DRONET_PARAMS.fwd_index    #
#-----------------------------------------------------------------------------#

from __future__ import annotations

import threading
import time
from typing import Optional


class CrazyflieLink:
    def __init__(self, uri: str = "radio://0/80/2M/E7E7E7E7E7", base_max_forward: float = 0.5,
                 mode: str = "fusion"):
        """mode:
          'monitor'    : only read the CNN outputs, never write anything
          'supervisor' : works with the ORIGINAL firmware: the VLM scales the max
                         forward speed (DRONET_PARAMS.fwd_index) and can land
          'fusion'     : needs the patched firmware: speed scale + yaw bias + heartbeat
        """
        import cflib.crtp
        from cflib.crazyflie import Crazyflie
        from cflib.crazyflie.log import LogConfig
        from cflib.crazyflie.syncCrazyflie import SyncCrazyflie

        assert mode in ("monitor", "supervisor", "fusion")
        self.mode = mode
        self.uri = uri
        self.base_max_forward = base_max_forward
        self.steer = 0.0
        self.coll = 0.0
        self.fwd_vel = 0.0
        self.ang_vel = 0.0
        self.last_log_t = 0.0
        self._hb = 0
        self._lock = threading.Lock()
        self._last_scale = None

        cflib.crtp.init_drivers()
        self._scf = SyncCrazyflie(uri, cf=Crazyflie(rw_cache="./cache"))
        self._scf.open_link()
        self.cf = self._scf.cf

        log = LogConfig(name="DRONET_LOG", period_in_ms=50)
        for v in ("steering", "collision", "fwd_vel", "ang_vel"):
            log.add_variable(f"DRONET_LOG.{v}", "float")
        self.cf.log.add_config(log)
        log.data_received_cb.add_callback(self._on_log)
        log.start()
        self._log = log
        if mode == "fusion":
            self._set("VLM.enable", 1)
        print(f"[Crazyflie] connected to {uri} (mode={mode})")

    def _on_log(self, timestamp, data, logconf):
        with self._lock:
            self.steer = data["DRONET_LOG.steering"]
            self.coll = data["DRONET_LOG.collision"]
            self.fwd_vel = data["DRONET_LOG.fwd_vel"]
            self.ang_vel = data["DRONET_LOG.ang_vel"]
            self.last_log_t = time.time()

    def cnn_outputs(self):
        with self._lock:
            return self.steer, self.coll

    def _set(self, name, value):
        self.cf.param.set_value(name, str(value))

    def send(self, yaw_bias: float, speed_scale: float, land: bool = False):
        """Send the fused VLM command to the drone, according to the mode."""
        if self.mode == "monitor":
            return
        if land:
            self.land()
            return
        if self.mode == "supervisor":
            scale = round(max(0.0, min(1.0, speed_scale)), 2)
            if scale != self._last_scale:  # only send changes: the radio is shared
                self._set("DRONET_PARAMS.fwd_index", f"{self.base_max_forward * scale:.3f}")
                self._last_scale = scale
            return
        # fusion mode (patched firmware)
        self._hb = (self._hb + 1) % 65536
        self._set("VLM.yaw_bias", f"{yaw_bias:.3f}")
        self._set("VLM.spd_scale", f"{speed_scale:.3f}")
        self._set("VLM.heartbeat", self._hb)

    def takeoff(self):
        if self.mode != "monitor":
            self._set("START_STOP.fly", 1)

    def land(self):
        if self.mode != "monitor":
            self._set("START_STOP.fly", 0)

    def close(self):
        try:
            if self.mode == "supervisor":
                self._set("DRONET_PARAMS.fwd_index", f"{self.base_max_forward:.3f}")
            elif self.mode == "fusion":
                self._set("VLM.yaw_bias", "0")
                self._set("VLM.spd_scale", "1")
            self._log.stop()
        finally:
            self._scf.close_link()
