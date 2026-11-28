"""
DroneAgent: LLM planning loop on top of the DroNet reflex layer.

    user command ──► LLM (Ollama, tool calling) ──► tool call ──► Skills
         ▲                                                          │
         └──────── JSON result + fresh perception summary ◄─────────┘

The LLM decides *what* to do (a few calls per minute); the ControlLoop +
SafetyGovernor decide *how fast* and *whether* it is safe (10 Hz); DroNet and
stereo depth provide the reflexes (~30 Hz on the VPU).
"""

from __future__ import annotations

import json
import time

from .llm import extract_tool_calls
from .skills import Aborted, Skills
from .tools import TOOL_SPECS, dispatch

SYSTEM_PROMPT = """You are the mission pilot of a small indoor drone.
Its forward camera is an OAK-D Lite: a DroNet neural network gives a steering
hint and a collision probability, and stereo depth gives the distance ahead.
You control the drone ONLY through the provided tools.

Frame: forward/right/up are relative to the drone's nose. Positive turn = right.

Rules:
- Work in small steps (<= 3 m). Call `status` or `scan` when unsure what is around.
- A safety layer slows or blocks forward motion near obstacles. If a result says
  "blocked", do not retry the same move: turn, scan, or pick another direction.
- Use `look` to identify objects or doorways; use `explore` for free-form
  obstacle-avoiding flight.
- Do not take off or land unless the mission needs it. If the vehicle is not
  airborne, call `takeoff` first.
- Always end with `finish`, giving a short summary in the same language the user
  wrote in (Bangla or English).
- If no tool calling is available, reply with ONE JSON object:
  {"tool": "<name>", "args": {...}}"""


class DroneAgent:
    def __init__(self, llm, skills: Skills, max_steps: int = 25, log=print):
        self.llm, self.skills, self.max_steps, self.log = llm, skills, max_steps, log
        self.mission_log: list[str] = []       # short memory across missions

    def _system(self) -> dict:
        extra = ""
        if self.mission_log:
            extra = "\n\nPrevious missions this session:\n- " + "\n- ".join(self.mission_log[-5:])
        if self.skills.places:
            extra += "\nSaved places: " + ", ".join(self.skills.places)
        return {"role": "system", "content": SYSTEM_PROMPT + extra}

    def run(self, command: str) -> str:
        self.skills.abort.clear()
        status = json.dumps(self.skills.status())
        messages = [self._system(),
                    {"role": "user", "content": f"{command}\n\n[current status] {status}"}]
        t0 = time.time()
        summary = None
        try:
            for step in range(1, self.max_steps + 1):
                msg = self.llm.chat(messages, TOOL_SPECS)
                msg = {k: v for k, v in msg.items() if k in ("role", "content", "tool_calls")}
                msg.setdefault("role", "assistant")
                messages.append(msg)
                calls = extract_tool_calls(msg)
                if not calls:                                   # plain answer
                    summary = (msg.get("content") or "").strip() or "(no answer)"
                    break
                for name, args in calls:
                    if name == "finish":
                        summary = str(args.get("summary", "")).strip() or "done"
                        break
                    self.log(f"  [{step:02d}] {name}({json.dumps(args, ensure_ascii=False)})")
                    result = dispatch(self.skills, name, args)
                    result.setdefault("now", self.skills.store.get().summary())
                    self.log(f"       -> {json.dumps(result, ensure_ascii=False)[:220]}")
                    messages.append({"role": "tool", "tool_name": name,
                                     "content": json.dumps(result, ensure_ascii=False)})
                if summary is not None:
                    break
            else:
                summary = f"stopped after {self.max_steps} steps without finishing"
                self.skills.hover(0.5)
        except Aborted:
            summary = "mission aborted by pilot - hovering"
        except (ConnectionError, RuntimeError) as exc:
            self.skills.loop.cancel()
            summary = f"LLM error, hovering: {exc}"
        self.mission_log.append(f"'{command[:60]}' -> {summary[:120]} ({time.time()-t0:.0f}s)")
        return summary
