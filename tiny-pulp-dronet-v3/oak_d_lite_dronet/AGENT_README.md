# DroNet Agent — LLM mission pilot for PULP-DroNet on OAK-D Lite

This adds a local LLM "brain" on top of the existing tiny-PULP-DroNet v3 + stereo depth pipeline. You give a mission in plain English or Bangla, and a local Ollama model plans it by calling tools. DroNet, the stereo depth and a safety governor keep the drone from hitting things while it flies.

```
 "উড়ে গিয়ে বাক্সগুলো খুঁজে ফিরে এসো"  /  "find the boxes and come back"
        │
        ▼
 ┌──────────────── STRATEGIC  (seconds) ────────────────┐
 │ DroneAgent  ─ Ollama LLM (qwen3 / llama3.2 / …)       │  plans with tools:
 │             ─ optional VLM (qwen2.5vl) for `look`     │  move · turn · scan · explore
 └───────────────────────┬──────────────────────────────┘  look · status · takeoff · land
                         │ tool calls / JSON results        remember_place · go_to_place
 ┌───────────── TACTICAL  (10 Hz) ───────────────────────┐
 │ Skills → ControlLoop → SafetyGovernor → Backend        │  hover is streamed while
 │   (bounded, time-limited behaviours)  (veto/scale)     │  the LLM is thinking
 └───────────────────────┬──────────────────────────────┘
                         │ PerceptionStore
 ┌───────────── REFLEX  (~30 Hz, on the VPU) ────────────┐
 │ tiny-PULP-DroNet blob: steer + collision               │
 │ StereoDepth: distance ahead + left/right/up/down bias  │
 └──────────────────────────────────────────────────────┘
        Backends: SimBackend (sim / dry-run) · MavlinkBackend (ArduPilot GUIDED)
```

## Quick start

```bash
cd tiny-pulp-dronet-v3/oak_d_lite_dronet
pip install -r requirements.txt pymavlink

# 0) No hardware, no Ollama: scripted demo in the simulated room
PYTHONUTF8=1 python run_agent.py --sim --demo

# 1) Simulation + your local LLM
ollama pull qwen3.5:latest
PYTHONUTF8=1 python run_agent.py --sim
drone> take off, scan the room, fly to the most open side and come back home

# 2) Real OAK-D Lite, dry run (camera real, motion simulated: see what it WOULD do)
PYTHONUTF8=1 python run_agent.py --display --vision-model qwen2.5vl:3b

# 3) ArduPilot SITL or a real FC (vehicle in GUIDED mode)
PYTHONUTF8=1 python run_agent.py --mavlink-url tcp:127.0.0.1:5763 --display
```

REPL commands: a mission in plain language · `status` · `stop` (or `থামো`) · `land` · `quit`.
Ctrl+C aborts the mission and hovers. Ctrl+C twice within 2 s lands and quits.

## Safety model (read before flying)

| Layer | What it guarantees |
|---|---|
| SafetyGovernor (every 10 Hz tick) | Forward motion is scaled down when the obstacle is 2 m → 1 m away and stopped below 1 m. It is also stopped when DroNet's collision value is above 0.7. Speed and yaw are capped, and there's an altitude ceiling and a geofence radius from home. If perception goes stale for 0.5 s, the drone hovers. Turning is never blocked, so the drone can always turn away. |
| Skills | Each step is at most 3 m and 180°, and every skill is time-limited. A move that stays blocked for 1.5 s ends with `blocked`, and the LLM is told so it can re-plan. |
| Takeoff | The agent can't arm a real vehicle unless you pass `--allow-takeoff`. Without it, take off manually, switch to GUIDED, then give missions. |
| LLM failure | If Ollama is down or the model returns bad output, the drone hovers and the mission ends with an error. |

The LLM never sends velocities directly. It can only call the tools in `agent/tools.py`, and every resulting command goes through the governor. Test in `--sim`, then in dry run, then in SITL, then tethered, before free flight.

## Files

```
run_agent.py         CLI / REPL (sim, dry-run, MAVLink)
agent/state.py       Cmd, Perception, thread-safe PerceptionStore
agent/perception.py  OakPerception (reuses run_dronet_oak.build_pipeline) · SimPerception/SimWorld
agent/safety.py      Limits + SafetyGovernor
agent/control.py     10 Hz ControlLoop + Behavior (dead-reckoned motion report)
agent/skills.py      move, turn, hover, explore (DroNet cruise), scan, look, places, takeoff, land
agent/tools.py       tool JSON schemas + validated dispatch
agent/llm.py         OllamaClient (tool calling + JSON fallback), VisionClient, ScriptedLLM
agent/agent.py       DroneAgent planning loop + system prompt
tests/test_agent.py  22 hardware-free tests (python -m pytest tests -q)
```

## Notes
- **Model choice:** any Ollama model with tool calling works (qwen3.5:latest, qwen3:4b, llama3.2:3b). Models without tool support fall back to emitting `{"tool": ..., "args": ...}` JSON. Thinking is off by default to keep latency low; `--think` turns it on.
- **`explore`** is the original DroNet behaviour, with the paper's low-pass filters (α = 0.7 on speed, β = 0.5 on yaw) and speed scaled by (1 − collision). When blocked, it keeps yawing toward the more open side instead of freezing.
- **Positions:** in dry run they're dead-reckoned, so `go_to_place` is only approximate. With MAVLink they come from the FC's `LOCAL_POSITION_NED` (needs optical flow, VIO or GPS for real accuracy).
- **Extending:** to add a skill, write a method in `skills.py` and add its schema in `tools.py`.
