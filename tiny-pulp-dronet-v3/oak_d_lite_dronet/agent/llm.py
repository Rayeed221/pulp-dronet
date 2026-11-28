"""
LLM clients for the drone agent - local Ollama, no extra dependencies.

    OllamaClient   /api/chat with native tool calling. If the model returns no
                   tool_calls but prints a JSON object like
                   {"tool": "move", "args": {...}} that is used instead, so
                   small models without tool support still work.
    VisionClient   asks an Ollama vision model (qwen2.5vl, gemma3, llava...)
                   about the current camera frame.
    ScriptedLLM    replays canned replies - used by tests and --sim demos.
"""

from __future__ import annotations

import base64
import json
import re
import struct
import urllib.error
import urllib.request
import zlib
from typing import Callable, Optional

import numpy as np

Transport = Callable[[str, dict, float], dict]


def http_post_json(url: str, payload: dict, timeout: float) -> dict:
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", "replace")
        raise RuntimeError(f"Ollama HTTP {e.code}: {body[:300]}") from e
    except urllib.error.URLError as e:
        raise ConnectionError(f"cannot reach Ollama at {url} ({e.reason}). "
                              "Is `ollama serve` running?") from e


class OllamaClient:
    def __init__(self, model: str = "qwen3.5:latest", host: str = "http://localhost:11434",
                 timeout: float = 120.0, think: Optional[bool] = False,
                 temperature: float = 0.2, transport: Optional[Transport] = None):
        self.model, self.host, self.timeout = model, host.rstrip("/"), timeout
        self.think, self.temperature = think, temperature
        self._post = transport or http_post_json

    def chat(self, messages: list, tools: Optional[list] = None) -> dict:
        payload = {"model": self.model, "messages": messages, "stream": False,
                   "options": {"temperature": self.temperature}}
        if tools:
            payload["tools"] = tools
        if self.think is not None:
            payload["think"] = self.think
        try:
            resp = self._post(f"{self.host}/api/chat", payload, self.timeout)
        except RuntimeError as e:
            # models without thinking support reject the "think" field
            if "think" in payload and "think" in str(e).lower():
                payload.pop("think")
                self.think = None
                resp = self._post(f"{self.host}/api/chat", payload, self.timeout)
            else:
                raise
        return resp.get("message", {"role": "assistant", "content": ""})


def extract_tool_calls(message: dict) -> list[tuple[str, dict]]:
    """Return [(name, args)] from a native tool_calls list or a JSON fallback."""
    calls = []
    for tc in message.get("tool_calls") or []:
        fn = tc.get("function", tc)
        args = fn.get("arguments") or {}
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                args = {}
        calls.append((fn.get("name", ""), args))
    if calls:
        return calls

    text = message.get("content") or ""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    for blob in re.findall(r"\{.*\}", text, flags=re.S)[:1]:
        try:
            obj = json.loads(blob)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and isinstance(obj.get("tool"), str):
            calls.append((obj["tool"], obj.get("args") or obj.get("arguments") or {}))
    return calls


# ---------------------------------------------------------------------------
def encode_png_gray(img: np.ndarray) -> bytes:
    """Minimal grayscale PNG encoder (stdlib only)."""
    img = np.ascontiguousarray(img, dtype=np.uint8)
    h, w = img.shape[:2]
    raw = b"".join(b"\x00" + img[r].tobytes() for r in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

    return (b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


class VisionClient:
    def __init__(self, model: str = "qwen2.5vl:3b", host: str = "http://localhost:11434",
                 timeout: float = 120.0, transport: Optional[Transport] = None):
        self.model, self.host, self.timeout = model, host.rstrip("/"), timeout
        self._post = transport or http_post_json

    def describe(self, frame: np.ndarray, question: str) -> str:
        img_b64 = base64.b64encode(encode_png_gray(frame)).decode("ascii")
        prompt = ("This is a grayscale image from a drone's forward-facing camera. "
                  "Answer briefly and concretely (objects, rough position left/centre/right, "
                  f"how far they look, openings/doors/paths).\nQuestion: {question}")
        resp = self._post(f"{self.host}/api/chat",
                          {"model": self.model, "stream": False,
                           "messages": [{"role": "user", "content": prompt, "images": [img_b64]}]},
                          self.timeout)
        return (resp.get("message", {}).get("content") or "").strip()


class ScriptedLLM:
    """Replays a list of assistant messages; repeats a final 'finish' when exhausted."""

    def __init__(self, replies: list[dict]):
        self.replies = list(replies)
        self.seen: list[list] = []

    def chat(self, messages: list, tools: Optional[list] = None) -> dict:
        self.seen.append(list(messages))
        if self.replies:
            return self.replies.pop(0)
        return {"role": "assistant", "content": "",
                "tool_calls": [{"function": {"name": "finish",
                                             "arguments": {"summary": "script ended"}}}]}


def tool_call(_tool: str, **args) -> dict:
    """Helper to build a scripted assistant message with one tool call."""
    return {"role": "assistant", "content": "",
            "tool_calls": [{"function": {"name": _tool, "arguments": args}}]}
