"""
oaksim tests (no GPU, no hardware).   cd oakd_sim && python -m pytest tests -q
On headless Linux set MUJOCO_GL=egl (Windows needs nothing).
"""

import math
import socket
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DRONET_DIR = ROOT.parent / "tiny-pulp-dronet-v3" / "oak_d_lite_dronet"

from oaksim.oak.spec import OakSpec
from oaksim.oak.stereo import emulate_depth
from oaksim.sim.core import SimCore
from oaksim.world.generator import TEMPLATES, Scenario, build_world


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def airborne_core(template="empty", alt=1.2, render=False, **kw):
    core = SimCore.from_scenario(Scenario(template=template, seed=1, **kw), render=render)
    core.fc.set_mode("GUIDED")
    assert core.fc.arm(True)[0]
    assert core.fc.takeoff(alt, core.pos)[0]
    core.step(4.0)
    return core


# ---------------------------------------------------------------------------
class TestWorlds:
    @pytest.mark.parametrize("tpl", TEMPLATES)
    def test_every_template_compiles(self, tpl):
        import mujoco
        xml, info = build_world(Scenario(template=tpl, seed=3))
        m = mujoco.MjModel.from_xml_string(xml)
        assert m.nu == 4 and m.ncam >= 3
        if tpl != "empty":
            assert info["objects"]

    def test_spawn_zone_is_clear(self):
        sc = Scenario(template="room", seed=5, obstacle_count=40)
        _, info = build_world(sc)
        for o in info["objects"]:
            if o["radius"] > 0:
                assert math.hypot(o["pos"][0], o["pos"][1]) - o["radius"] > 1.0

    def test_same_seed_same_world(self):
        a, _ = build_world(Scenario(template="forest", seed=9))
        b, _ = build_world(Scenario(template="forest", seed=9))
        c, _ = build_world(Scenario(template="forest", seed=10))
        assert a == b and a != c

    def test_validation(self, tmp_path):
        with pytest.raises(ValueError):
            Scenario.from_dict({"template": "volcano"})
        with pytest.raises(ValueError):
            Scenario.from_dict({"template": "room", "rm_rf": True})
        sc = Scenario.from_dict({"template": "corridor", "obstacles": {"count": 3},
                                 "objects": [{"type": "box", "pos": [3, 0, 0.5], "size": [0.2, 0.2, 0.5],
                                              "label": "test box"}]})
        p = tmp_path / "w.yaml"
        sc.save(p)
        sc2 = Scenario.load(p)
        assert sc2.obstacle_count == 3 and sc2.objects[0]["label"] == "test box"
        _, info = build_world(sc2)
        assert any(o["kind"] == "test box" for o in info["objects"])


# ---------------------------------------------------------------------------
class TestFlight:
    def test_takeoff_and_hover(self):
        core = airborne_core()
        assert core.pos[2] == pytest.approx(1.2, abs=0.15)
        core.step(3.0)
        assert np.linalg.norm(core.vel) < 0.1 and abs(core.pos[0]) < 0.1

    def test_body_velocity_and_yaw_sign(self):
        core = airborne_core()
        core.fc.set_velocity_body_frd(1.0, 0.0, 0.0, 0.0)
        core.step(3.0)
        assert core.vel[0] == pytest.approx(1.0, abs=0.15)          # north
        core.fc.set_velocity_body_frd(0.0, 0.5, 0.0, 0.0)          # FRD right = east = -y (FLU)
        core.step(3.0)
        assert core.vel[1] == pytest.approx(-0.5, abs=0.1)
        y0 = core.yaw
        core.fc.set_velocity_body_frd(0.0, 0.0, 0.0, 0.4)          # + yaw rate = clockwise
        core.step(2.0)
        assert core.yaw - y0 == pytest.approx(-0.8, abs=0.15)

    def test_velocity_timeout_holds(self):
        core = airborne_core()
        core.fc.set_velocity_body_frd(1.0, 0, 0, 0)
        core.step(5.0)
        assert np.linalg.norm(core.vel) < 0.15                       # 3 s timeout -> hold

    def test_land_disarms(self):
        core = airborne_core()
        core.fc.set_mode("LAND")
        core.step(8.0)
        assert core.landed() and not core.fc.s.armed

    def test_takeoff_requires_guided_and_armed(self):
        core = SimCore.from_scenario(Scenario(template="empty"), render=False)
        assert not core.fc.takeoff(1.0, core.pos)[0]
        core.fc.set_mode("GUIDED")
        assert not core.fc.takeoff(1.0, core.pos)[0]

    def test_collision_detected(self):
        sc = Scenario(template="empty", objects=[{"type": "box", "pos": [3, 0, 1.5],
                                                  "size": [0.2, 2, 1.5]}])
        core = SimCore.from_scenario(sc, render=False)
        core.fc.set_mode("GUIDED"); core.fc.arm(True); core.fc.takeoff(1.2, core.pos)
        core.step(4)
        for _ in range(8):
            core.fc.set_velocity_body_frd(1.5, 0, 0, 0)
            core.step(0.5)
        assert core.collisions and core.collisions[0]["with"].startswith("object")


# ---------------------------------------------------------------------------
class TestOak:
    def test_render_and_depth(self):
        sc = Scenario(template="empty", objects=[{"type": "box", "pos": [3.0, 0, 1.2],
                                                  "size": [0.1, 1.5, 1.2]}])
        core = SimCore.from_scenario(sc)
        core.fc.set_mode("GUIDED"); core.fc.arm(True); core.fc.takeoff(1.2, core.pos)
        core.step(4)
        b = core.oak.capture()
        assert b.left.shape == (400, 640) and b.left.dtype == np.uint8
        wall = 3.0 - 0.1 - (0.10 + 0.0095)                            # box face minus OAK mount
        assert b.gt_depth[200, 320] == pytest.approx(wall, abs=0.08)
        d = emulate_depth(b.gt_depth, b.left, core.oak_spec)
        assert d.dtype == np.uint16
        core.oak.close()

    def test_stereo_emulation_properties(self):
        spec = OakSpec()
        rng = np.random.default_rng(0)
        tex = rng.integers(0, 255, (400, 640)).astype(np.uint8)
        gt = np.full((400, 640), 2.0, np.float32)
        d = emulate_depth(gt, tex, spec, rng)
        valid = d[d > 0]
        assert valid.size > 0.9 * d.size and abs(np.median(valid) - 2000) < 120
        assert (emulate_depth(gt, np.full_like(tex, 128), spec, rng) == 0).all()   # no texture
        assert (emulate_depth(np.full_like(gt, 0.2), tex, spec, rng) == 0).all()   # < min depth


# ---------------------------------------------------------------------------
class TestEndToEnd:
    def test_mavlink_companion_session(self):
        pytest.importorskip("pymavlink")
        from pymavlink import mavutil
        from oaksim.fc.mavlink_server import MavlinkEndpoint
        core = SimCore.from_scenario(Scenario(template="empty"), render=False)
        port = free_port()
        ep = MavlinkEndpoint(port, core.fc, core.telemetry)
        ep.start()
        stop = threading.Event()
        def physics():
            while not stop.is_set():
                core.step_realtime()
                time.sleep(0.002)

        th = threading.Thread(target=physics, daemon=True)
        th.start()
        c = mavutil.mavlink_connection(f"tcp:127.0.0.1:{port}", source_system=255)
        assert c.wait_heartbeat(timeout=5)
        time.sleep(1.0)                         # let the drone settle on its skids
        c.set_mode("GUIDED")
        t_arm = time.time()
        while not core.fc.s.armed and time.time() - t_arm < 10:
            c.arducopter_arm()
            time.sleep(0.5)
        assert core.fc.s.armed
        c.mav.command_long_send(1, 1, mavutil.mavlink.MAV_CMD_NAV_TAKEOFF, 0, 0, 0, 0, 0, 0, 0, 1.0)
        t0 = time.time()
        alt = 0
        while time.time() - t0 < 8 and alt < 0.9:
            m = c.recv_match(type="LOCAL_POSITION_NED", blocking=True, timeout=1)
            if m:
                alt = -m.z
        stop.set()
        ep.stop()
        assert alt >= 0.9 and c.flightmode == "GUIDED"

    def test_run_dronet_pipeline_unchanged(self, monkeypatch):
        """build_pipeline() from run_dronet_oak.py runs against the virtual OAK."""
        if not (DRONET_DIR / "run_dronet_oak.py").exists():
            pytest.skip("pulp-dronet OAK folder not next to oakd_sim")
        import oaksim.sim_dai as sim_dai
        from oaksim.oak.link import OakDeviceServer
        monkeypatch.setitem(sys.modules, "depthai", sim_dai)
        sys.path.insert(0, str(DRONET_DIR))
        import run_dronet_oak as rdo
        sc = Scenario(template="empty", objects=[{"type": "box", "pos": [2.5, 0, 1.2],
                                                  "size": [0.1, 2, 1.2]}], textures=True)
        core = SimCore.from_scenario(sc)
        core.fc.set_mode("GUIDED"); core.fc.arm(True); core.fc.takeoff(1.2, core.pos)
        core.step(4)
        port = free_port()
        srv = OakDeviceServer(port=port, log=lambda *a: None)
        srv.start()
        monkeypatch.setenv("OAKSIM_DEVICE", f"127.0.0.1:{port}")
        pipeline, q_nn, q_prev, q_depth = rdo.build_pipeline(rdo.DEFAULT_BLOB, use_depth=True)
        pipeline.start()
        got = {}
        t0 = time.time()
        while time.time() - t0 < 20 and len(got) < 3:
            srv.publish(core.oak.capture())
            time.sleep(0.05)
            for k, q in (("nn", q_nn), ("prev", q_prev), ("depth", q_depth)):
                m = q.tryGet()
                if m is not None:
                    got[k] = m
        pipeline.stop()
        srv.stop()
        assert set(got) == {"nn", "prev", "depth"}
        assert got["prev"].getCvFrame().shape == (200, 200)
        steer = float(got["nn"].getTensor("steer").flat[0])
        coll = float(got["nn"].getTensor("coll").flat[0])
        assert -5 < steer < 5 and 0 <= coll <= 1
        d = got["depth"].getCvFrame()
        assert d.dtype == np.uint16 and d.shape == (400, 640)
        assert 1500 < rdo.get_center_depth_mm(d) < 2700     # box ~2.3 m ahead
        core.oak.close()
