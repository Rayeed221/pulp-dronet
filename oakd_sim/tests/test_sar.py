"""Search-and-rescue stack tests (buildings, IMU, mapping, planning, SLAM backends)."""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from oaksim.mapping.voxel import FREE, OCC, UNKNOWN, VoxelMap
from oaksim.sar.planner import Planner
from oaksim.sim.core import SimCore
from oaksim.slam.base import SimVIO, T_from
from oaksim.world.generator import Scenario, build_world


def building(**kw):
    d = dict(name="t", template="building", seed=3, floors=2, victims=3, damage=0.5)
    d.update(kw)
    return Scenario(**d)


class TestBuilding:
    def test_compiles_with_ground_truth(self):
        import mujoco
        xml, info = build_world(building(floors=3))
        mujoco.MjModel.from_xml_string(xml)
        B = info["building"]
        assert B["floors"] == 3 and len(B["victims"]) == 3
        assert {r["floor"] for r in B["rooms"]} == {0, 1, 2}
        assert len(B["stair_path"]) == 7 * 2                       # one U-stair per floor gap

    def test_stair_rises_one_storey_per_flight_pair(self):
        _, info = build_world(building(floors=2, floor_height=3.2))
        z = [p[2] for p in info["building"]["stair_path"]]
        assert z[0] == pytest.approx(1.0) and z[-1] == pytest.approx(3.2 + 1.0)
        assert all(b >= a - 1e-6 for a, b in zip(z, z[1:]))        # monotonic climb

    def test_victims_inside_their_rooms(self):
        _, info = build_world(building(floors=2, victims=6))
        rooms = {r["id"]: r for r in info["building"]["rooms"]}
        for v in info["building"]["victims"]:
            r = rooms[v["room"]]
            assert r["x0"] < v["pos"][0] < r["x1"] and r["y0"] < v["pos"][1] < r["y1"]

    def test_spawn_outside_entrance(self):
        sc = building()
        sc.validate()
        assert sc.spawn[0] < 0

    def test_validation(self):
        with pytest.raises(ValueError):
            Scenario.from_dict({"template": "building", "floors": 12})


class TestIMU:
    def test_core_imu_stream_rate_and_gravity(self):
        core = SimCore.from_scenario(Scenario(template="empty"), render=False)
        core.step(1.0)
        core.pop_imu()
        core.step(1.0)
        s = core.pop_imu()
        assert 190 <= len(s) <= 210
        acc = np.array([a for _, a, _ in s])
        assert acc[:, 2].mean() == pytest.approx(9.81, abs=0.2)     # resting: +g on body z

    def test_sim_dai_imu_node(self):
        import oaksim.sim_dai as dai
        from oaksim.sim.runner import imu_to_optical
        p = dai.Pipeline()
        imu = p.create(dai.node.IMU)
        imu.enableIMUSensor([dai.IMUSensor.ACCELEROMETER_RAW, dai.IMUSensor.GYROSCOPE_RAW], 200)
        imu.setBatchReportThreshold(5)
        q = imu.out.createOutputQueue(10)
        samples = imu_to_optical([(0.01 * i, [0.0, 0.0, 9.81], [0.1, 0.0, 0.0]) for i in range(10)])
        imu._feed({"imu": {"samples": samples}})
        m = q.get(timeout=1)
        assert len(m.packets) == 5
        a = m.packets[0].acceleroMeter
        assert (a.x, a.y, a.z) == pytest.approx((0.0, -9.81, 0.0))    # optical frame: y down
        assert m.packets[0].gyroscope.z == pytest.approx(0.1)


class TestMapping:
    def _wall_scene(self):
        vm = VoxelMap([-1, -3, 0], [6, 3, 3], res=0.2)
        depth = np.full((400, 640), 3000, np.uint16)                   # wall 3 m ahead
        K = [[432.0, 0, 319.5], [0, 432.0, 199.5], [0, 0, 1]]
        # camera at (0,0,1.2) looking +x: optical z = world x, x = -y, y = -z
        R = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)
        vm.integrate(depth, K, T_from(R, [0, 0, 1.2]))
        return vm

    def test_free_then_occupied(self):
        vm = self._wall_scene()
        assert vm.query([1.5, 0, 1.2]) == FREE
        assert vm.query([3.05, 0, 1.2]) == OCC
        assert vm.query([4.5, 0, 1.2]) == UNKNOWN
        assert vm.query([-0.8, 0, 1.2]) == UNKNOWN                    # behind the camera

    def test_planner_finds_frontier_and_path(self):
        vm = self._wall_scene()
        vm.carve([0, 0, 1.2])
        floor = np.zeros((400, 640), np.uint16)
        pl = Planner(vm, inflate_xy=0.3, inflate_z=0.2)
        pl.update([0, 0, 1.2])
        fr = pl.frontiers(min_size=3, min_cost_m=0.4)
        assert fr
        path = pl.path_to(fr[0].goal)
        assert len(path) >= 1 and np.linalg.norm(path[-1] - fr[0].goal) < 0.3

    def test_height_above_surface_follows_steps(self):
        vm = VoxelMap([0, 0, 0], [4, 1, 4], res=0.2)
        for i in range(10):                                            # a staircase along x
            ijk = vm.idx(np.array([[0.2 + 0.4 * i, 0.5, 0.15 + 0.2 * i]]))[0]
            vm.L[ijk[0]:ijk[0] + 2, :, ijk[2]] = 2.0
            vm.seen[ijk[0]:ijk[0] + 2, :, ijk[2]] = True
        pl = Planner(vm)
        hab = pl._height_above_surface(vm.state() == OCC)
        k = vm.idx(np.array([[3.0, 0.5, 2.9]]))[0]
        assert hab[tuple(k)] == pytest.approx(1.2, abs=0.25)          # 1.2 m above the step below


class TestSlam:
    def test_simvio_drifts_but_stays_bounded(self):
        core = SimCore.from_scenario(Scenario(template="empty"), render=False)
        core.fc.set_mode("GUIDED"); core.fc.arm(True); core.fc.takeoff(1.2, core.pos)
        core.step(4)
        vio = SimVIO(drift_pct=2.0, seed=1)
        for _ in range(60):
            core.fc.set_velocity_body_frd(1.0, 0, 0, 0.2)
            core.step(0.25)
            T = vio.update(core, None, None, [])
        err = np.linalg.norm(T[:3, 3] - core.pos)
        assert 0.0 < err < 1.5

    def test_rtabmap_without_device_gives_clear_error(self):
        dai = pytest.importorskip("depthai")
        if getattr(dai, "IS_SIMULATED", False) or dai.Device.getAllAvailableDevices():
            pytest.skip("needs the real depthai and no OAK attached")
        from oaksim.slam.rtabmap_bridge import RtabmapBridge
        core = SimCore.from_scenario(Scenario(template="empty"), render=False)
        with pytest.raises(RuntimeError, match="OAK connected"):
            RtabmapBridge(core)
