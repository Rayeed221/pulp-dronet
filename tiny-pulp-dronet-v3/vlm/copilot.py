#-----------------------------------------------------------------------------#
# File:    vlm/copilot.py                                                     #
# The VLM co-pilot: runs Qwen3.5-0.8B asynchronously on the latest frame,     #
# keeps a memory of what the drone saw (where it has been / where it goes),   #
# and answers free questions about the current view.                          #
#-----------------------------------------------------------------------------#

from __future__ import annotations

import collections
import threading
import time
from dataclasses import dataclass
from typing import Deque, Optional, Tuple

from PIL import Image

from . import prompts
from .backends import VLMBackend, VLMError
from .scene import SceneUnderstanding, parse_scene


@dataclass
class Observation:
    t: float
    scene: SceneUnderstanding
    steer: Optional[float]
    coll: Optional[float]
    action: str = ""

    def line(self, t0: float) -> str:
        cnn = "n/a" if self.steer is None else f"steer {self.steer:+.2f}, coll {self.coll:.2f}"
        return f"t+{self.t - t0:5.1f}s | {self.scene.description or self.scene.short()} | {cnn} | {self.action}"


class TripMemory:
    """Rolling memory of the last observations: gives the VLM a sense of
    where the drone has been and where it is going."""

    def __init__(self, maxlen: int = 20):
        self.obs: Deque[Observation] = collections.deque(maxlen=maxlen)
        self.t0 = time.time()
        self.summary = ""

    def add(self, o: Observation):
        self.obs.append(o)

    def lines(self, n: int = 10):
        return [o.line(self.t0) for o in list(self.obs)[-n:]]

    def last_scene(self) -> Optional[SceneUnderstanding]:
        return self.obs[-1].scene if self.obs else None


class VLMCopilot:
    """Asynchronous VLM worker.

    - `submit(frame, steer, coll)` hands over the latest frame (non-blocking;
      older pending frames are dropped).
    - `latest()` returns the most recent (SceneUnderstanding, time).
    - `ask(question)` answers a free question about the latest frame.
    - `summarize_trip()` asks the VLM where the drone has been / is going.
    """

    def __init__(self, backend: VLMBackend, goal: Optional[str] = None, mode: str = "navigate",
                 summary_every: int = 10, use_context: bool = False):
        assert mode in ("navigate", "describe", "explain")
        self.backend = backend
        self.goal = goal
        self.mode = mode
        self.summary_every = summary_every
        self.use_context = use_context
        self.memory = TripMemory()
        self._pending: Optional[Tuple[Image.Image, Optional[float], Optional[float]]] = None
        self._last_frame: Optional[Image.Image] = None
        self._latest: Optional[SceneUnderstanding] = None
        self._latest_t: Optional[float] = None
        self._lock = threading.Lock()
        self._event = threading.Event()
        self._run = False
        self._thread = None
        self._backend_lock = threading.Lock()  # one request at a time on the model
        self.n_done = 0
        self.last_error = ""
        self.answers: Deque[Tuple[str, str]] = collections.deque(maxlen=10)

    # ---------------------------------------------------------------- worker
    def start(self):
        self._run = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def stop(self):
        self._run = False
        self._event.set()

    def submit(self, image: Image.Image, steer: Optional[float] = None, coll: Optional[float] = None):
        with self._lock:
            self._pending = (image, steer, coll)
            self._last_frame = image
        self._event.set()

    def _loop(self):
        while self._run:
            self._event.wait(0.5)
            self._event.clear()
            with self._lock:
                item, self._pending = self._pending, None
            if item is None:
                continue
            img, steer, coll = item
            try:
                scene = self.analyze(img, steer, coll)
            except VLMError as e:
                self.last_error = str(e)
                time.sleep(1.0)
                continue
            with self._lock:
                self._latest, self._latest_t = scene, time.time()
            self.n_done += 1
            if self.summary_every and self.n_done % self.summary_every == 0:
                try:
                    self.summarize_trip()
                except VLMError as e:
                    self.last_error = str(e)

    # ------------------------------------------------------------- one frame
    def analyze(self, image: Image.Image, steer: Optional[float] = None,
                coll: Optional[float] = None) -> SceneUnderstanding:
        """Synchronous analysis of one frame (used by the worker and the offline tools)."""
        with self._backend_lock:
            if self.mode == "navigate":
                last = self.memory.last_scene() if self.use_context else None
                prompt = prompts.navigate_prompt(self.goal, steer, coll,
                                                 last.description if last else None)
                text = self.backend.generate(prompt, [image], system=prompts.SYSTEM_PROMPT, json_mode=True)
                scene = parse_scene(text)
            else:
                if self.mode == "explain" and steer is not None:
                    prompt = prompts.explain_prompt(steer, coll)
                else:
                    prompt = prompts.DESCRIBE_PROMPT
                text = self.backend.generate(prompt, [image], system=prompts.SYSTEM_PROMPT)
                scene = SceneUnderstanding(description=text.strip(), raw=text, parsed_ok=True,
                                           confidence=0.0)  # free text: never drives the drone
            scene.latency_s = self.backend.last_latency_s
        self.memory.add(Observation(time.time(), scene, steer, coll, scene.suggested_action))
        return scene

    def latest(self) -> Tuple[Optional[SceneUnderstanding], Optional[float]]:
        with self._lock:
            return self._latest, self._latest_t

    # ------------------------------------------------------------ questions
    def ask(self, question: str, image: Optional[Image.Image] = None) -> str:
        image = image or self._last_frame
        imgs = [image] if image is not None else []
        ctx = ""
        if self.memory.obs:
            ctx = "Recent observations:\n" + "\n".join(self.memory.lines(5)) + "\n\n"
        if self.goal:
            ctx += f"Mission goal: {self.goal}\n"
        with self._backend_lock:
            ans = self.backend.generate(ctx + "Question: " + question, imgs, system=prompts.SYSTEM_PROMPT)
        self.answers.append((question, ans))
        return ans

    def summarize_trip(self) -> str:
        if not self.memory.obs:
            return ""
        prompt = prompts.trip_summary_prompt(self.memory.lines(10), self.goal)
        with self._backend_lock:
            s = self.backend.generate(prompt, [], system=prompts.SYSTEM_PROMPT)
        self.memory.summary = s.strip()
        return self.memory.summary
