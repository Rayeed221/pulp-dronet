"""Tool schemas (Ollama / OpenAI function format) and dispatcher."""

from __future__ import annotations

from .skills import Skills


def _fn(name: str, desc: str, props: dict | None = None, required: list | None = None) -> dict:
    return {"type": "function", "function": {
        "name": name, "description": desc,
        "parameters": {"type": "object", "properties": props or {},
                       "required": required or []}}}


_num = lambda d: {"type": "number", "description": d}
_str = lambda d: {"type": "string", "description": d}

TOOL_SPECS = [
    _fn("status", "Get current perception (depth ahead, DroNet collision/steer, open side), "
        "pose, safety events and saved places."),
    _fn("takeoff", "Take off and hover at an altitude.", {"altitude_m": _num("0.5-3 m")}),
    _fn("land", "Land at the current position."),
    _fn("move", "Fly a short straight step in the body frame (max 3 m per axis). "
        "Forward motion is automatically slowed/blocked near obstacles.",
        {"forward_m": _num("+ forward / - backward"), "right_m": _num("+ right / - left"),
         "up_m": _num("+ up / - down"), "speed": _num("m/s, 0.1-0.8, default 0.4")}),
    _fn("turn", "Yaw in place.", {"degrees": _num("+ clockwise(right) / - left, max 180")},
        ["degrees"]),
    _fn("hover", "Hold position.", {"seconds": _num("0.1-15")}),
    _fn("explore", "Autonomous DroNet cruise: fly forward following the neural steering "
        "and avoiding obstacles for some seconds.",
        {"seconds": _num("1-60"), "speed": _num("m/s, default 0.5")}),
    _fn("scan", "Spin 360 degrees and report how open each direction is. Use before "
        "moving into unknown space."),
    _fn("look", "Ask the vision model about the current camera view.",
        {"question": _str("what to look for")}),
    _fn("remember_place", "Save the current position under a name.",
        {"name": _str("place name")}, ["name"]),
    _fn("go_to_place", "Fly back towards a saved place (max 3 m per call).",
        {"name": _str("place name"), "speed": _num("m/s")}, ["name"]),
    _fn("finish", "End the mission and report to the user.",
        {"summary": _str("what was done / found, in the user's language")}, ["summary"]),
]

TOOL_NAMES = {t["function"]["name"] for t in TOOL_SPECS}


def dispatch(skills: Skills, name: str, args: dict) -> dict:
    if name not in TOOL_NAMES or name == "finish":
        return {"error": f"unknown tool '{name}'", "available": sorted(TOOL_NAMES)}
    allowed = TOOL_SPECS[[t["function"]["name"] for t in TOOL_SPECS].index(name)]
    allowed = set(allowed["function"]["parameters"]["properties"])
    clean = {k: v for k, v in (args or {}).items() if k in allowed}
    try:
        return getattr(skills, name)(**clean)
    except (TypeError, ValueError) as exc:
        return {"error": f"bad arguments for {name}: {exc}"}
