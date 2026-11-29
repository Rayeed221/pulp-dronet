"""World helpers: preview renders and natural-language world creation via Ollama."""

from __future__ import annotations

import json
import re
import urllib.request
from dataclasses import asdict
from pathlib import Path
from typing import Optional

import numpy as np

from .generator import TEMPLATES, Scenario, build_world


def preview(sc: Scenario, out_png: Path, base_dir: Optional[Path] = None) -> Path:
    """Top-down map + what the OAK left camera sees at spawn."""
    import cv2
    import mujoco
    xml, info = build_world(sc, base_dir=base_dir)
    if sc.template == "building":
        return _preview_building(sc, out_png, base_dir)
    long = sc.template in ("corridor", "dhaka_alley")
    span = (sc.corridor_length + 4 if long else max(sc.size)) * 1.05
    cx = sc.spawn[0] + sc.corridor_length / 2 - 2 if long else 0.0
    xml = xml.replace("<worldbody>", f'<worldbody>\n    <camera name="top" pos="{cx:.2f} 0 60" '
                      f'xyaxes="1 0 0 0 1 0" projection="orthographic" fovy="{span * 400 / 640:.2f}"/>')
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    d.qpos[2] = 1.2
    mujoco.mj_forward(m, d)
    r = mujoco.Renderer(m, 400, 640)
    opt = mujoco.MjvOption()
    opt.geomgroup[2] = 0                      # hide ceilings / canopies / buildings from above
    r.update_scene(d, camera="top", scene_option=opt)
    top = r.render()[..., ::-1]
    r.update_scene(d, camera="cam_left")
    oak = r.render()[..., ::-1]
    r.close()
    img = np.hstack([top, oak])
    cv2.putText(img, f"{sc.name} ({sc.template}) - top view", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (255, 255, 255), 2)
    cv2.putText(img, "OAK-D Lite left camera at spawn, 1.2 m", (650, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (255, 255, 255), 2)
    out_png = Path(out_png)
    cv2.imwrite(str(out_png), img)
    return out_png


def _preview_building(sc: Scenario, out_png: Path, base_dir=None) -> Path:
    """Cut-away isometric view (roof, slabs and one facade hidden) + a view up the stairs."""
    import cv2
    import mujoco
    from .building import FLIGHT_X0, CORR_HALF, STAIR_W
    xml, info = build_world(sc, base_dir=base_dir)
    B = info["building"]
    L, Htot = B["length"], B["floors"] * B["floor_height"]
    cams = (f'<camera name="iso" pos="{L / 2:.1f} {-(L * 0.9 + 6):.1f} {Htot + L * 0.45:.1f}" '
            f'xyaxes="1 0 0 0 0.5 0.87" fovy="50"/>'
            f'<camera name="stairs" pos="{FLIGHT_X0 - 0.9:.2f} {CORR_HALF + STAIR_W / 4:.2f} 1.0" '
            f'xyaxes="0 -1 0 0.45 0 0.9" fovy="75"/>')
    xml = xml.replace("<worldbody>", "<worldbody>\n    " + cams)
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    r = mujoco.Renderer(m, 480, 800)
    opt = mujoco.MjvOption()
    opt.geomgroup[2] = 0
    r.update_scene(d, camera="iso", scene_option=opt)
    iso = r.render()[..., ::-1].copy()
    r2 = mujoco.Renderer(m, 480, 400)
    r2.update_scene(d, camera="stairs")
    st = r2.render()[..., ::-1].copy()
    r.close(); r2.close()
    img = np.hstack([iso, st])
    vs = ", ".join(f"F{v['floor']} {v['room_name']}" for v in B["victims"])
    cv2.putText(img, f"{sc.name}: {B['floors']} floors, {B['kind']}, damage {sc.damage}", (10, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    cv2.putText(img, f"victims: {vs}"[:110], (10, 470), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    cv2.putText(img, "view up the stairwell", (810, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    cv2.imwrite(str(out_png), img)
    return Path(out_png)


_PROMPT = """You design test worlds for a small indoor/outdoor drone simulator.
Return ONLY a JSON object with these keys (omit any you don't need):
  name (string), template (one of: {templates}), seed (int),
  size ([x_m, y_m], 4-60), height (m, 2-15), obstacle_count (0-60),
  textures (bool), lighting ("bright"|"dim"|"dark"|"random"), fog (bool),
  corridor_width (m, 1.2-6, corridor/dhaka_alley only), corridor_length (m, 8-80),
  objects: list of extra primitives {{"type": "box"|"cylinder"|"sphere"|"capsule",
           "pos": [x,y,z], "size": [...], "label": "what it is", "rgba": "r g b 1"}}
Coordinates: metres, x forward from the drone spawn at (0,0), y to the LEFT, z up.
Keep a 1.5 m clear zone around (0,0). Request: {request}"""


def scenario_from_prompt(request: str, model: str = "qwen3.5:latest",
                         host: str = "http://localhost:11434", retries: int = 2) -> Scenario:
    msgs = [{"role": "user", "content": _PROMPT.format(templates=", ".join(TEMPLATES), request=request)}]
    last_err = None
    for _ in range(retries + 1):
        payload = {"model": model, "messages": msgs, "stream": False, "format": "json",
                   "think": False, "options": {"temperature": 0.4}}
        req = urllib.request.Request(f"{host.rstrip('/')}/api/chat", data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                content = json.loads(r.read())["message"]["content"]
        except Exception as exc:
            if "think" in payload and "think" in str(exc).lower():
                payload.pop("think")
                continue
            raise ConnectionError(f"Ollama request failed: {exc}") from exc
        content = re.sub(r"<think>.*?</think>", "", content, flags=re.S)
        try:
            d = json.loads(re.search(r"\{.*\}", content, re.S).group(0))
            d.setdefault("name", re.sub(r"\W+", "_", request.lower())[:40].strip("_") or "llm_world")
            for k in ("size",):
                if k in d:
                    d[k] = tuple(d[k])
            return Scenario.from_dict(d)
        except Exception as exc:       # feed the validation error back and retry
            last_err = exc
            msgs += [{"role": "assistant", "content": content},
                     {"role": "user", "content": f"That was invalid: {exc}. Return corrected JSON only."}]
    raise ValueError(f"LLM could not produce a valid scenario: {last_err}")
