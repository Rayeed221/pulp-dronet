"""
LLM drone agent on top of tiny-PULP-DroNet v3 + OAK-D Lite.

Talk to the drone in plain English or Bangla; a local Ollama LLM plans the
mission with tools (move, turn, scan, explore, look, ...) while DroNet + stereo
depth + the safety governor handle obstacles in real time.

Examples:
    # 1. Pure simulation (no camera, no drone) - try this first
    python run_agent.py --sim
    python run_agent.py --sim --demo            # scripted, no Ollama needed

    # 2. Real OAK-D Lite, no flight controller (dry run: see what it WOULD do)
    python run_agent.py --display

    # 3. Real OAK-D Lite + ArduPilot (SITL or real FC in GUIDED mode)
    python run_agent.py --mavlink-url tcp:127.0.0.1:5763 --display

    # one-shot command
    python run_agent.py --sim --command "take off, find the boxes and come back"

While a mission runs: type `stop` (or Ctrl+C) to abort and hover.
Ctrl+C twice within 2 s: land and quit.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from agent import (ControlLoop, DroneAgent, Limits, OllamaClient, PerceptionStore,
                   SafetyGovernor, ScriptedLLM, SimBackend, SimPerception, Skills,
                   VisionClient, tool_call)

DEFAULT_BLOB = SCRIPT_DIR / "dronet_tiny_openvino_2022.1_5shave.blob"


def demo_script() -> ScriptedLLM:
    return ScriptedLLM([
        tool_call("takeoff", altitude_m=1.0),
        tool_call("remember_place", name="home"),
        tool_call("scan"),
        tool_call("move", forward_m=3.0, speed=0.5),      # pillar ahead -> gets blocked
        tool_call("look", question="what is in front of me?"),
        tool_call("turn", degrees=-60),
        tool_call("explore", seconds=6),
        tool_call("go_to_place", name="home"),
        tool_call("land"),
        tool_call("finish", summary="Demo done: scanned, got blocked by the pillar, "
                                    "explored around it and returned home."),
    ])


def build(args):
    store = PerceptionStore()
    limits = Limits(max_fwd=args.max_speed, fence_radius_m=args.fence_radius,
                    max_alt_m=args.max_alt)
    governor = SafetyGovernor(limits)
    sim_describe = None
    status_text = {"s": "idle"}

    if args.sim:
        backend = SimBackend("sim", airborne=False)
        perception = SimPerception(store, backend)
        sim_describe = perception.describe_view
    else:
        from agent import OakPerception
        if args.mavlink_url:
            from agent import MavlinkBackend
            backend = MavlinkBackend(args.mavlink_url, allow_takeoff=args.allow_takeoff)
        else:
            print("No --mavlink-url: DRY RUN (commands are simulated, camera is real)")
            backend = SimBackend("dry-run", airborne=True)
        perception = OakPerception(store, args.blob, use_depth=not args.no_depth,
                                   display=args.display, status_fn=lambda: status_text["s"])
        if args.no_depth:
            print("WARNING: --no-depth - only the DroNet CNN guards forward motion")

    perception.start()
    perception.ready.wait(20)
    if perception.error:
        raise SystemExit(f"perception failed: {perception.error}")

    loop = ControlLoop(backend, store, governor, rate_hz=10)
    loop.start()

    vision = VisionClient(args.vision_model, args.ollama_host) if args.vision_model else None
    skills = Skills(loop, store, backend, governor, vision=vision, sim_describe=sim_describe)
    llm = demo_script() if args.demo else OllamaClient(args.model, args.ollama_host,
                                                       think=args.think)
    agent = DroneAgent(llm, skills, max_steps=args.max_steps)
    return agent, skills, loop, backend, perception, status_text


def main():
    ap = argparse.ArgumentParser(description="LLM drone agent for PULP-DroNet on OAK-D Lite")
    ap.add_argument("--sim", action="store_true", help="simulated world, no hardware")
    ap.add_argument("--demo", action="store_true", help="scripted LLM (no Ollama needed)")
    ap.add_argument("--blob", type=Path, default=DEFAULT_BLOB)
    ap.add_argument("--no-depth", action="store_true")
    ap.add_argument("--display", action="store_true", help="OpenCV window (real camera)")
    ap.add_argument("--mavlink-url", default=None, help="e.g. tcp:127.0.0.1:5763 or COM5")
    ap.add_argument("--allow-takeoff", action="store_true",
                    help="let the agent arm + take off a REAL vehicle (off by default)")
    ap.add_argument("--model", default="qwen3.5:latest", help="Ollama chat model with tool support")
    ap.add_argument("--vision-model", default=None, help="Ollama VLM, e.g. qwen2.5vl:3b")
    ap.add_argument("--ollama-host", default="http://localhost:11434")
    ap.add_argument("--think", action="store_true",
                    help="let thinking models (qwen3) reason before each action - slower")
    ap.add_argument("--max-speed", type=float, default=0.6)
    ap.add_argument("--max-alt", type=float, default=2.5)
    ap.add_argument("--fence-radius", type=float, default=8.0)
    ap.add_argument("--max-steps", type=int, default=25)
    ap.add_argument("--command", default=None, help="run one mission and exit")
    args = ap.parse_args()

    agent, skills, loop, backend, perception, status_text = build(args)
    mode = "SIM" if args.sim else ("MAVLINK " + args.mavlink_url if args.mavlink_url else "DRY-RUN")
    llm_name = "scripted demo" if args.demo else args.model
    print(f"\nDroNet agent ready  |  mode: {mode}  |  LLM: {llm_name}"
          f"  |  vision: {args.vision_model or ('sim' if args.sim else 'off')}")
    print("Commands: a mission in plain language, `status`, `stop`, `land`, `quit`.\n")

    mission = {"thread": None}

    def start_mission(text: str):
        def work():
            status_text["s"] = "mission: " + text
            print(f"\n>>> {agent.run(text)}\n")
            status_text["s"] = "idle"
        t = threading.Thread(target=work, daemon=True)
        mission["thread"] = t
        t.start()
        return t

    def busy():
        return mission["thread"] is not None and mission["thread"].is_alive()

    def abort():
        skills.abort.set()
        loop.cancel()
        print("\n!! aborted - hovering")

    last_sigint = 0.0
    try:
        if args.command or args.demo:
            t = start_mission(args.command or "run the demo mission")
            while t.is_alive():
                t.join(0.2)
            return
        while True:
            try:
                text = input("drone> ").strip()
            except KeyboardInterrupt:
                if time.time() - last_sigint < 2.0:
                    print("\nLanding and quitting...")
                    abort()
                    print(backend.land())
                    break
                last_sigint = time.time()
                abort()
                print("(Ctrl+C again within 2 s to land and quit)")
                continue
            except EOFError:
                break
            low = text.lower()
            if not text:
                continue
            if low in ("stop", "s", "abort", "থামো"):
                abort()
            elif low in ("quit", "exit", "q"):
                if busy():
                    abort()
                break
            elif low == "status":
                print(json.dumps(skills.status(), indent=2, ensure_ascii=False))
            elif low == "land":
                abort()
                print(skills.land())
            elif busy():
                print("mission running - type `stop` first")
            else:
                start_mission(text)
    finally:
        loop.shutdown()
        perception.stop()
        time.sleep(0.2)
        backend.close()


if __name__ == "__main__":
    main()
