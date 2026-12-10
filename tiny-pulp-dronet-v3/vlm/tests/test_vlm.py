"""Unit tests for the VLM integration (no model needed).

Run from tiny-pulp-dronet-v3/:   python -m pytest vlm/tests -q
"""

import io
import json
import os
import socket
import struct
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from vlm import prompts  # noqa: E402
from vlm.backends import create_backend, strip_thinking  # noqa: E402
from vlm.copilot import VLMCopilot  # noqa: E402
from vlm.fusion import DronetVLMFusion, FusionConfig  # noqa: E402
from vlm.scene import SceneUnderstanding, extract_json, parse_scene  # noqa: E402
from vlm.sources import AIDeckSource  # noqa: E402


def gray_frame(v=128):
    return Image.new("L", (324, 244), v)


# ----------------------------------------------------------------- parsing
def test_extract_json_variants():
    assert extract_json('{"a": 1}') == {"a": 1}
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('Sure! Here it is: {"a": {"b": "}"}} hope it helps') == {"a": {"b": "}"}}
    assert extract_json('{"a": True, "b": [1,2,],}') == {"a": True, "b": [1, 2]}
    assert extract_json("no json here") is None


def test_parse_scene_normalizes_fields():
    s = parse_scene(json.dumps({
        "scene": "corridor", "description": "a box ahead",
        "obstacles": [{"name": "box", "position": "in front", "distance": "near"}, "chair"],
        "free_space": "on the Left", "path_clear": "no", "suggested_action": "Turn Right",
        "goal_visible": "yes", "goal_direction": "right side", "confidence": 3}))
    assert s.parsed_ok
    assert s.obstacles[0]["position"] == "center"
    assert s.obstacles[1]["name"] == "chair"
    assert s.free_space == "left"
    assert s.path_clear is False
    assert s.suggested_action == "turn_right"
    assert s.goal_visible and s.goal_direction == "right"
    assert s.confidence == 1.0


def test_parse_scene_free_text_fallback():
    s = parse_scene("I think the drone should stop, there is a wall.")
    assert not s.parsed_ok
    assert s.suggested_action == "stop"
    assert s.confidence < 0.3  # too low to drive the drone with default config


def test_strip_thinking():
    assert strip_thinking("<think>hmm</think>\nanswer") == "answer"
    assert strip_thinking("answer") == "answer"


def test_prompts_contain_goal_and_cnn():
    p = prompts.navigate_prompt(goal="the red door", steer=0.5, coll=0.8)
    assert "the red door" in p and "+0.50" in p and "0.80" in p and "turn_left" in p


# ------------------------------------------------------------------ fusion
def scene(**kw):
    base = dict(parsed_ok=True, confidence=0.9, path_clear=True, suggested_action="go_forward")
    base.update(kw)
    return SceneUnderstanding(**base)


def test_fusion_without_vlm_is_pure_dronet():
    f = DronetVLMFusion(FusionConfig(max_forward=0.5, yaw_scaling=90))
    c = f.fuse(0.2, 0.1, None)
    assert c.forward_velocity == pytest.approx(0.45)
    assert c.yaw_rate == pytest.approx(18.0)
    assert not c.vlm_used


def test_fusion_vlm_never_speeds_up_or_overrides_brake():
    f = DronetVLMFusion()
    # CNN says collision: emergency brake, whatever the VLM says
    c = f.fuse(0.0, 0.95, scene(suggested_action="go_forward"), time.time())
    assert c.forward_velocity == 0.0
    for action in ("go_forward", "turn_left", "turn_right", "slow_down", "stop", "land"):
        c = f.fuse(0.0, 0.2, scene(suggested_action=action), time.time())
        assert c.speed_scale <= 1.0
        assert c.forward_velocity <= 0.8 * 0.5 + 1e-9
        assert abs(c.yaw_bias) <= f.cfg.max_yaw_bias


def test_fusion_actions():
    f = DronetVLMFusion()
    now = time.time()
    assert f.fuse(0, 0, scene(suggested_action="turn_left"), now).yaw_bias > 0
    assert f.fuse(0, 0, scene(suggested_action="turn_right"), now).yaw_bias < 0
    assert f.fuse(0, 0, scene(suggested_action="stop"), now).forward_velocity == 0
    assert f.fuse(0, 0, scene(suggested_action="land"), now).land
    assert f.fuse(0, 0, scene(suggested_action="slow_down"), now).speed_scale == 0.5
    c = f.fuse(0, 0, scene(path_clear=False, free_space="right"), now)
    assert c.speed_scale == f.cfg.blocked_scale and c.yaw_bias < 0
    c = f.fuse(0, 0, scene(goal_visible=True, goal_direction="left"), now)
    assert c.yaw_bias == pytest.approx(f.cfg.goal_bias)


def test_fusion_ignores_stale_and_unconfident_answers():
    f = DronetVLMFusion(FusionConfig(max_age_s=2.0))
    now = time.time()
    assert not f.fuse(0, 0, scene(suggested_action="stop"), now - 5, now).vlm_used
    assert not f.fuse(0, 0, scene(suggested_action="stop", confidence=0.1), now, now).vlm_used


# ----------------------------------------------------------------- copilot
def test_copilot_with_mock_backend():
    be = create_backend("mock")
    cp = VLMCopilot(be, goal="the exit", summary_every=0)
    s = cp.analyze(gray_frame(), 0.1, 0.3)
    assert s.parsed_ok and s.suggested_action == "turn_right"
    assert be.calls[-1]["n_images"] == 1 and "the exit" in be.calls[-1]["prompt"]
    assert cp.ask("what do you see?")
    assert cp.summarize_trip()


def test_copilot_async_worker():
    cp = VLMCopilot(create_backend("mock"), summary_every=2).start()
    for _ in range(3):
        cp.submit(gray_frame(), 0.0, 0.1)
        time.sleep(0.15)
    deadline = time.time() + 3
    while cp.latest()[0] is None and time.time() < deadline:
        time.sleep(0.05)
    cp.stop()
    assert cp.latest()[0] is not None
    assert cp.n_done >= 1


# ---------------------------------------------------------- AI-deck stream
def jpeg_bytes(v):
    b = io.BytesIO()
    gray_frame(v).save(b, format="JPEG")
    return b.getvalue()


def test_aideck_source_decodes_stream_with_timestamps():
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = srv.getsockname()[1]

    def serve():
        conn, _ = srv.accept()
        for v in (10, 100, 200, 50):
            data = jpeg_bytes(v) + struct.pack("<Q", int(time.time() * 1e6))  # trailing timestamp
            for i in range(0, len(data), 300):  # fragmented like the Wi-Fi link
                conn.sendall(data[i:i + 300])
            time.sleep(0.05)
        time.sleep(0.3)
        conn.close()

    threading.Thread(target=serve, daemon=True).start()
    src = AIDeckSource("127.0.0.1", port).start()
    time.sleep(0.8)
    f = src.latest(wait=1)
    src.stop()
    srv.close()
    assert src.frames_received >= 3  # last frame is only complete when the next SOI arrives
    assert f is not None and f[1].size == (324, 244)


# ------------------------------------------------- HTTP backends (fake server)
class _FakeHandler(BaseHTTPRequestHandler):
    last = {}

    def log_message(self, *a):
        pass

    def do_GET(self):
        self._reply({"models": [{"name": "qwen3.5:0.8b"}], "data": []})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _FakeHandler.last = {"path": self.path, "body": body}
        answer = '{"scene": "lab", "suggested_action": "slow_down", "confidence": 0.8}'
        if self.path == "/api/chat":
            self._reply({"message": {"role": "assistant", "content": answer}})
        else:
            self._reply({"choices": [{"message": {"content": "<think></think>" + answer}}]})

    def _reply(self, obj):
        data = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


@pytest.fixture(scope="module")
def fake_server():
    pytest.importorskip("requests")
    srv = HTTPServer(("127.0.0.1", 0), _FakeHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def test_ollama_backend_request(fake_server):
    be = create_backend("ollama", host=fake_server)
    assert be.health_check()
    s = parse_scene(be.generate("analyze", [gray_frame()], system="sys", json_mode=True))
    body = _FakeHandler.last["body"]
    assert body["model"] == "qwen3.5:0.8b"
    assert body["think"] is False and body["format"] == "json"
    assert len(body["messages"][-1]["images"]) == 1
    assert s.suggested_action == "slow_down"


def test_openai_backend_request(fake_server):
    be = create_backend("vllm", base_url=fake_server + "/v1")
    out = be.generate("analyze", [gray_frame()], json_mode=True)
    body = _FakeHandler.last["body"]
    assert _FakeHandler.last["path"] == "/v1/chat/completions"
    assert body["model"] == "Qwen/Qwen3.5-0.8B"
    assert body["messages"][-1]["content"][0]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert out.startswith("{")  # <think> block stripped


# ------------------------------------------------- Crazyflie link (fake cflib)
def _install_fake_cflib(monkeypatch):
    import types
    params = []

    class Param:
        def set_value(self, name, value):
            params.append((name, value))

    class Cb:
        def add_callback(self, cb):
            self.cb = cb

    class LogConfig:
        def __init__(self, name, period_in_ms):
            self.vars, self.data_received_cb = [], Cb()

        def add_variable(self, n, t):
            self.vars.append(n)

        def start(self):
            pass

        def stop(self):
            pass

    class Crazyflie:
        def __init__(self, rw_cache=None):
            self.param = Param()
            self.log = types.SimpleNamespace(add_config=lambda c: None)

    class SyncCrazyflie:
        def __init__(self, uri, cf):
            self.cf = cf

        def open_link(self):
            pass

        def close_link(self):
            pass

    mods = {
        "cflib": types.ModuleType("cflib"),
        "cflib.crtp": types.SimpleNamespace(init_drivers=lambda: None),
        "cflib.crazyflie": types.SimpleNamespace(Crazyflie=Crazyflie),
        "cflib.crazyflie.log": types.SimpleNamespace(LogConfig=LogConfig),
        "cflib.crazyflie.syncCrazyflie": types.SimpleNamespace(SyncCrazyflie=SyncCrazyflie),
    }
    mods["cflib"].crtp = mods["cflib.crtp"]
    for k, v in mods.items():
        monkeypatch.setitem(sys.modules, k, v)
    return params


def test_crazyflie_link_modes(monkeypatch):
    params = _install_fake_cflib(monkeypatch)
    from vlm.crazyflie_link import CrazyflieLink

    link = CrazyflieLink(mode="fusion")
    link._on_log(0, {"DRONET_LOG.steering": 0.3, "DRONET_LOG.collision": 0.6,
                     "DRONET_LOG.fwd_vel": 0.1, "DRONET_LOG.ang_vel": 5.0}, None)
    assert link.cnn_outputs() == (0.3, 0.6)
    params.clear()
    link.send(0.25, 0.5)
    assert [p[0] for p in params] == ["VLM.yaw_bias", "VLM.spd_scale", "VLM.heartbeat"]
    params.clear()
    link.send(0.0, 0.0, land=True)
    assert params == [("START_STOP.fly", "0")]
    link.close()

    params.clear()
    sup = CrazyflieLink(mode="supervisor", base_max_forward=0.5)
    sup.send(0.4, 0.5)
    sup.send(0.4, 0.5)  # unchanged: not re-sent
    assert params == [("DRONET_PARAMS.fwd_index", "0.250")]

    params.clear()
    mon = CrazyflieLink(mode="monitor")
    mon.send(0.4, 0.0, land=True)
    mon.takeoff()
    assert params == []
