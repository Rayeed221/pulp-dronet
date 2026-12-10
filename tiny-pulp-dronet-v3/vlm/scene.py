#-----------------------------------------------------------------------------#
# File:    vlm/scene.py                                                       #
# Structured scene understanding + robust parsing of the VLM's JSON answer.   #
# A 0.8B model does not always return perfect JSON, so parsing is tolerant.   #
#-----------------------------------------------------------------------------#

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

from .prompts import ACTIONS

_DIRECTIONS = ("left", "center", "right")


@dataclass
class SceneUnderstanding:
    scene: str = "unknown"
    description: str = ""
    obstacles: List[Dict[str, str]] = field(default_factory=list)
    free_space: str = "unknown"
    path_clear: Optional[bool] = None
    suggested_action: str = "go_forward"
    goal_visible: bool = False
    goal_direction: str = "unknown"
    confidence: float = 0.5
    raw: str = ""
    parsed_ok: bool = False
    latency_s: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def short(self) -> str:
        """One-line summary, used for the on-screen overlay and the trip memory."""
        obs = ", ".join(f"{o.get('name', '?')}({o.get('position', '?')},{o.get('distance', '?')})"
                        for o in self.obstacles[:3]) or "no obstacles"
        return f"{self.scene}: {obs}; free={self.free_space}; advice={self.suggested_action}"


def extract_json(text: str) -> Optional[Dict[str, Any]]:
    """Find and decode the first JSON object in a (possibly messy) LLM answer."""
    if not text:
        return None
    text = text.strip()
    # remove markdown fences ```json ... ```
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE | re.MULTILINE).strip()
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    # scan for the first balanced {...}
    start = text.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(text)):
            c = text[i]
            if in_str:
                if esc:
                    esc = False
                elif c == "\\":
                    esc = True
                elif c == '"':
                    in_str = False
                continue
            if c == '"':
                in_str = True
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    candidate = text[start:i + 1]
                    for fix in (candidate, _lenient(candidate)):
                        try:
                            obj = json.loads(fix)
                            if isinstance(obj, dict):
                                return obj
                        except Exception:
                            continue
                    break
        start = text.find("{", start + 1)
    return None


def _lenient(s: str) -> str:
    """Fix the most common small-model JSON mistakes."""
    s = re.sub(r",\s*([}\]])", r"\1", s)                    # trailing commas
    s = re.sub(r"\bTrue\b", "true", s)
    s = re.sub(r"\bFalse\b", "false", s)
    s = re.sub(r"\bNone\b", "null", s)
    if '"' not in s and "'" in s:
        s = s.replace("'", '"')
    return s


def _to_bool(v) -> Optional[bool]:
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return bool(v)
    if isinstance(v, str):
        v = v.strip().lower()
        if v in ("true", "yes", "y", "1", "clear"):
            return True
        if v in ("false", "no", "n", "0", "blocked"):
            return False
    return None


def _norm_dir(v) -> str:
    v = str(v or "").strip().lower()
    for d in _DIRECTIONS:
        if d in v:
            return d
    if "front" in v or "ahead" in v or "middle" in v or "straight" in v:
        return "center"
    if "none" in v or "no" == v:
        return "none"
    return "unknown"


def _norm_action(v) -> str:
    v = str(v or "").strip().lower().replace(" ", "_").replace("-", "_")
    if v in ACTIONS:
        return v
    if "land" in v:
        return "land"
    if "stop" in v or "hover" in v or "brake" in v:
        return "stop"
    if "left" in v:
        return "turn_left"
    if "right" in v:
        return "turn_right"
    if "slow" in v:
        return "slow_down"
    return "go_forward"


def parse_scene(text: str) -> SceneUnderstanding:
    """Parse the VLM answer to the navigation prompt into a SceneUnderstanding."""
    s = SceneUnderstanding(raw=text or "")
    obj = extract_json(text)
    if obj is None:
        # free-text fallback: keep the text as description, guess the action
        s.description = (text or "").strip()[:300]
        s.suggested_action = _norm_action(text) if text else "go_forward"
        s.confidence = 0.2
        return s

    s.parsed_ok = True
    s.scene = str(obj.get("scene", s.scene))[:60]
    s.description = str(obj.get("description", obj.get("caption", "")))[:300]
    obstacles = obj.get("obstacles", [])
    if isinstance(obstacles, list):
        for o in obstacles[:8]:
            if isinstance(o, dict):
                s.obstacles.append({
                    "name": str(o.get("name", "object"))[:40],
                    "position": _norm_dir(o.get("position")),
                    "distance": str(o.get("distance", "unknown")).lower()[:10],
                })
            elif isinstance(o, str):
                s.obstacles.append({"name": o[:40], "position": "unknown", "distance": "unknown"})
    s.free_space = _norm_dir(obj.get("free_space"))
    s.path_clear = _to_bool(obj.get("path_clear"))
    s.suggested_action = _norm_action(obj.get("suggested_action", obj.get("action")))
    s.goal_visible = bool(_to_bool(obj.get("goal_visible")) or False)
    s.goal_direction = _norm_dir(obj.get("goal_direction"))
    try:
        s.confidence = float(obj.get("confidence", 0.5))
        s.confidence = min(1.0, max(0.0, s.confidence))
    except (TypeError, ValueError):
        s.confidence = 0.5
    return s
