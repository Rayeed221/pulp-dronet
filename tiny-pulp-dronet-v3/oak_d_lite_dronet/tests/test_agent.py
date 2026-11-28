"""
Hardware-free tests for the drone agent.

    cd tiny-pulp-dronet-v3/oak_d_lite_dronet
    python -m pytest tests -q
"""

import json
import math
import sys
import threading
import time
import zlib
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent import (Cmd, ControlLoop, DroneAgent, Limits, OllamaClient, Perception,
                   PerceptionStore, SafetyGovernor, ScriptedLLM, SimBackend, SimPerception,
                   SimWorld, Skills, tool_call)
from agent.llm import encode_png_gray, extract_tool_calls
from agent.tools import TOOL_SPECS, dispatch


# ---------------------------------------------------------------------------
def fresh(**kw) -> Perception:
    return Perception(t=time.time(), **kw)


class TestGovernor:
    def test_blocks_forward_near_obstacle_but_allows_yaw(self):
        g = SafetyGovernor()
        out, why = g.filter(Cmd(vx=0.5, yaw=0.4), fresh(depth_mm=800))
        assert out.vx == 0 and out.yaw == pytest.approx(0.4)
        assert any("blocked" in r for r in why)

    def test_slows_between_stop_and_slow(self):
        out, _ = SafetyGovernor().filter(Cmd(vx=0.8), fresh(depth_mm=1500))
        assert out.vx == pytest.approx(0.4)

    def test_dronet_collision_blocks(self):
        out, _ = SafetyGovernor().filter(Cmd(vx=0.5), fresh(coll_cnn=0.9))
        assert out.vx == 0

    def test_backward_allowed_near_obstacle(self):
        out, _ = SafetyGovernor().filter(Cmd(vx=-0.2), fresh(depth_mm=500))
        assert out.vx == pytest.approx(-0.2)

    def test_stale_perception_hovers(self):
        out, why = SafetyGovernor().filter(Cmd(vx=0.5, yaw=0.5),
                                           Perception(t=time.time() - 2))
        assert out.is_zero() and "stale" in why[0]

    def test_estop(self):
        g = SafetyGovernor()
        g.estop()
        assert g.filter(Cmd(vx=0.5), fresh())[0].is_zero()
        g.clear_estop()
        assert g.filter(Cmd(vx=0.5), fresh())[0].vx == pytest.approx(0.5)

    def test_caps(self):
        out, _ = SafetyGovernor(Limits(max_fwd=0.6)).filter(Cmd(vx=5, vy=5, vz=-5, yaw=9), fresh())
        assert (out.vx, out.vy, out.vz, out.yaw) == (0.6, 0.5, -0.3, 0.8)

    def test_ceiling_and_fence(self):
        g = SafetyGovernor(Limits(max_alt_m=2.0, fence_radius_m=5.0))
        out, _ = g.filter(Cmd(vz=-0.3), fresh(), {"z_up": 2.1, "x": 0, "y": 0, "yaw_deg": 0})
        assert out.vz == 0
        out, _ = g.filter(Cmd(vx=0.5), fresh(), {"z_up": 1, "x": 5.5, "y": 0, "yaw_deg": 0})
        assert out.vx == 0                       # flying further out: blocked
        out, _ = g.filter(Cmd(vx=0.5), fresh(), {"z_up": 1, "x": 5.5, "y": 0, "yaw_deg": 180})
        assert out.vx == pytest.approx(0.5)      # flying back home: allowed


# ---------------------------------------------------------------------------
class TestLLMParsing:
    def test_native_tool_calls(self):
        msg = tool_call("move", forward_m=1.0)
        assert extract_tool_calls(msg) == [("move", {"forward_m": 1.0})]

    def test_string_arguments(self):
        msg = {"tool_calls": [{"function": {"name": "turn", "arguments": '{"degrees": 90}'}}]}
        assert extract_tool_calls(msg) == [("turn", {"degrees": 90})]

    def test_json_fallback_ignores_think(self):
        msg = {"content": '<think>{"tool": "land"}</think>\nSure: {"tool": "turn", "args": {"degrees": -45}}'}
        assert extract_tool_calls(msg) == [("turn", {"degrees": -45})]

    def test_plain_text_is_no_call(self):
        assert extract_tool_calls({"content": "Mission complete."}) == []

    def test_ollama_payload_and_think_fallback(self):
        sent = []

        def transport(url, payload, timeout):
            sent.append(dict(payload))
            if "think" in payload:
                raise RuntimeError('Ollama HTTP 400: {"error":"model does not support thinking"}')
            return {"message": tool_call("status")}

        c = OllamaClient("llama3.2:3b", transport=transport, think=False)
        msg = c.chat([{"role": "user", "content": "hi"}], TOOL_SPECS)
        assert extract_tool_calls(msg) == [("status", {})]
        assert sent[0]["tools"] and sent[0]["stream"] is False
        assert "think" not in sent[1] and c.think is None

    def test_png_encoder(self):
        img = (np.arange(200 * 200) % 256).astype(np.uint8).reshape(200, 200)
        png = encode_png_gray(img)
        assert png[:8] == b"\x89PNG\r\n\x1a\n"
        try:
            import cv2
            dec = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_GRAYSCALE)
            assert np.array_equal(dec, img)
        except ImportError:
            idat = png[png.index(b"IDAT") + 4:png.index(b"IEND") - 8]
            assert len(zlib.decompress(idat)) == 200 * 201


# ---------------------------------------------------------------------------
@pytest.fixture
def rig():
    store = PerceptionStore()
    backend = SimBackend("sim", airborne=True)
    world = SimWorld(walls=[], pillars=[(2.0, 0.0, 0.3)], labels={0: "a test pillar"})
    perception = SimPerception(store, backend, world)
    perception.start()
    gov = SafetyGovernor()
    loop = ControlLoop(backend, store, gov, rate_hz=20)
    loop.start()
    time.sleep(0.1)
    skills = Skills(loop, store, backend, gov, sim_describe=perception.describe_view)
    yield skills, backend
    loop.shutdown()
    perception.stop()


class TestSkills:
    def test_move_into_pillar_is_stopped(self, rig):
        skills, backend = rig
        rep = skills.move(forward_m=3.0, speed=0.8)
        assert rep["status"] in ("blocked", "stopped_short")
        gap = 2.0 - 0.3 - backend.pose()["x"]
        assert gap > 0.6, f"got within {gap:.2f} m of the pillar"

    def test_turn_accuracy(self, rig):
        skills, backend = rig
        skills.turn(90)
        assert backend.pose()["yaw_deg"] == pytest.approx(90, abs=6)

    def test_look_uses_sim_vision(self, rig):
        skills, _ = rig
        assert "test pillar" in skills.look()["answer"]

    def test_dispatch_validation(self, rig):
        skills, _ = rig
        assert "error" in dispatch(skills, "self_destruct", {})
        assert "error" in dispatch(skills, "turn", {})                     # missing arg
        rep = dispatch(skills, "turn", {"degrees": 10, "evil": 1})          # extra arg dropped
        assert rep["status"] == "completed"

    def test_not_airborne(self):
        store, backend = PerceptionStore(), SimBackend(airborne=False)
        gov = SafetyGovernor(Limits(require_perception=False))
        loop = ControlLoop(backend, store, gov)
        skills = Skills(loop, store, backend, gov)
        assert "error" in skills.move(forward_m=1)


class TestAgent:
    def test_scripted_mission(self, rig):
        skills, backend = rig
        llm = ScriptedLLM([tool_call("turn", degrees=90),
                           tool_call("move", forward_m=0.5, speed=0.5),
                           tool_call("finish", summary="done")])
        out = DroneAgent(llm, skills, log=lambda *a: None).run("go right")
        assert out == "done"
        assert backend.pose()["y"] == pytest.approx(0.5, abs=0.15)
        tool_msgs = [m for m in llm.seen[-1] if m["role"] == "tool"]
        assert len(tool_msgs) == 2 and "status" in json.loads(tool_msgs[1]["content"])

    def test_abort(self, rig):
        skills, backend = rig
        llm = ScriptedLLM([tool_call("hover", seconds=10)])
        agent = DroneAgent(llm, skills, log=lambda *a: None)
        res = {}
        t = threading.Thread(target=lambda: res.setdefault("r", agent.run("wait")))
        t.start()
        time.sleep(0.5)
        skills.abort.set()
        t.join(3)
        assert "aborted" in res["r"]

    def test_llm_connection_error(self, rig):
        skills, _ = rig

        class Down:
            def chat(self, *a, **k):
                raise ConnectionError("cannot reach Ollama")

        out = DroneAgent(Down(), skills, log=lambda *a: None).run("fly")
        assert "LLM error" in out
