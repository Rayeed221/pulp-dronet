#-----------------------------------------------------------------------------#
# File:    vlm/backends.py                                                    #
# Vision-Language Model (VLM) backends for PULP-Dronet.                       #
#                                                                             #
# Every backend exposes the same interface:                                   #
#     backend.generate(prompt, images=[PIL.Image, ...], system=None) -> str   #
#                                                                             #
# Supported backends (all run the Qwen3.5-0.8B VLM by default):               #
#   - "ollama"       : Ollama server, model tag `qwen3.5:0.8b`                #
#   - "transformers" : Hugging Face Transformers, repo `Qwen/Qwen3.5-0.8B`    #
#   - "openai"       : any OpenAI-compatible server (llama.cpp server, vLLM,  #
#                      SGLang, LM Studio, ...)                                #
#   - "mock"         : no model, deterministic answers (tests / dry runs)     #
#                                                                             #
# The VLM never runs on the drone: the GAP8 has 512 kB of L2 memory, while    #
# Qwen3.5-0.8B needs ~1-2 GB. It runs on the ground station (laptop / Jetson /#
# server) and receives the camera frames over the AI-deck Wi-Fi stream.       #
#-----------------------------------------------------------------------------#

from __future__ import annotations

import base64
import io
import json
import time
from typing import List, Optional, Sequence

from PIL import Image

DEFAULT_OLLAMA_MODEL = "qwen3.5:0.8b"
DEFAULT_HF_MODEL = "Qwen/Qwen3.5-0.8B"


################################################################################
# Helpers
################################################################################
def prepare_image(image: Image.Image, max_side: int = 448) -> Image.Image:
    """Convert to RGB and bound the resolution.

    The Himax camera is grayscale 324x244: the VLM expects 3 channels, so the
    gray channel is replicated. Large images are downscaled to keep the number
    of visual tokens (and the latency) small.
    """
    if image.mode != "RGB":
        image = image.convert("RGB")
    w, h = image.size
    scale = max_side / float(max(w, h))
    if scale < 1.0:
        image = image.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.BILINEAR)
    return image


def image_to_base64(image: Image.Image, fmt: str = "JPEG", quality: int = 90) -> str:
    buf = io.BytesIO()
    image.save(buf, format=fmt, quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


class VLMError(RuntimeError):
    pass


################################################################################
# Base class
################################################################################
class VLMBackend:
    """Common interface for all VLM backends."""

    name = "base"

    def __init__(self, max_new_tokens: int = 256, temperature: float = 0.2,
                 image_max_side: int = 448, json_mode: bool = False):
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.image_max_side = image_max_side
        self.json_mode = json_mode
        self.last_latency_s = 0.0

    def generate(self, prompt: str, images: Optional[Sequence[Image.Image]] = None,
                 system: Optional[str] = None, json_mode: Optional[bool] = None) -> str:
        images = [prepare_image(im, self.image_max_side) for im in (images or [])]
        json_mode = self.json_mode if json_mode is None else json_mode
        t0 = time.time()
        out = self._generate(prompt, images, system, json_mode)
        self.last_latency_s = time.time() - t0
        return strip_thinking(out)

    def _generate(self, prompt: str, images: List[Image.Image],
                  system: Optional[str], json_mode: bool) -> str:
        raise NotImplementedError

    def health_check(self) -> bool:
        return True

    def __repr__(self):
        return f"<{self.__class__.__name__}>"


def strip_thinking(text: str) -> str:
    """Qwen3.5 may emit a <think>...</think> block: drop it."""
    if text is None:
        return ""
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    return text.replace("<think>", "").strip()


################################################################################
# 1) Ollama  (ollama pull qwen3.5:0.8b)
################################################################################
class OllamaBackend(VLMBackend):
    name = "ollama"

    def __init__(self, model: str = DEFAULT_OLLAMA_MODEL, host: str = "http://localhost:11434",
                 timeout: float = 60.0, keep_alive: str = "30m", **kw):
        super().__init__(**kw)
        self.model = model
        self.host = host.rstrip("/")
        self.timeout = timeout
        self.keep_alive = keep_alive

    def _generate(self, prompt, images, system, json_mode):
        import requests
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        user_msg = {"role": "user", "content": prompt}
        if images:
            user_msg["images"] = [image_to_base64(im) for im in images]
        messages.append(user_msg)
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "think": False,  # fast, non-thinking mode: we need low latency
            "keep_alive": self.keep_alive,
            "options": {"temperature": self.temperature, "num_predict": self.max_new_tokens},
        }
        if json_mode:
            payload["format"] = "json"
        try:
            r = requests.post(f"{self.host}/api/chat", json=payload, timeout=self.timeout)
        except Exception as e:  # connection refused, timeout, ...
            raise VLMError(f"Ollama request failed ({self.host}): {e}") from e
        if r.status_code == 400 and "think" in r.text:
            # older Ollama versions do not know the `think` flag
            payload.pop("think", None)
            r = requests.post(f"{self.host}/api/chat", json=payload, timeout=self.timeout)
        if r.status_code != 200:
            raise VLMError(f"Ollama error {r.status_code}: {r.text[:300]}")
        return r.json().get("message", {}).get("content", "")

    def health_check(self) -> bool:
        import requests
        try:
            r = requests.get(f"{self.host}/api/tags", timeout=3)
            names = [m.get("name", "") for m in r.json().get("models", [])]
            if self.model not in names and f"{self.model}:latest" not in names:
                print(f"[VLM] Warning: model '{self.model}' not found in Ollama. Run: ollama pull {self.model}")
            return True
        except Exception as e:
            print(f"[VLM] Ollama not reachable at {self.host}: {e}")
            return False

    def __repr__(self):
        return f"<OllamaBackend model={self.model} host={self.host}>"


################################################################################
# 2) OpenAI-compatible server (llama.cpp `llama-server`, vLLM, SGLang, LM Studio)
################################################################################
class OpenAICompatBackend(VLMBackend):
    name = "openai"

    def __init__(self, model: str = DEFAULT_HF_MODEL, base_url: str = "http://localhost:8000/v1",
                 api_key: str = "EMPTY", timeout: float = 60.0, **kw):
        super().__init__(**kw)
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout

    def _generate(self, prompt, images, system, json_mode):
        import requests
        content = [{"type": "image_url",
                    "image_url": {"url": "data:image/jpeg;base64," + image_to_base64(im)}}
                   for im in images]
        content.append({"type": "text", "text": prompt})
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": content})
        payload = {
            "model": self.model,
            "messages": messages,
            "max_tokens": self.max_new_tokens,
            "temperature": self.temperature,
            # vLLM / SGLang: disable Qwen3.5 thinking mode
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        headers = {"Authorization": f"Bearer {self.api_key}"}
        try:
            r = requests.post(f"{self.base_url}/chat/completions", json=payload,
                              headers=headers, timeout=self.timeout)
            if r.status_code == 400 and json_mode:
                # some servers do not support response_format: retry without it
                payload.pop("response_format", None)
                r = requests.post(f"{self.base_url}/chat/completions", json=payload,
                                  headers=headers, timeout=self.timeout)
        except Exception as e:
            raise VLMError(f"OpenAI-compatible request failed ({self.base_url}): {e}") from e
        if r.status_code != 200:
            raise VLMError(f"Server error {r.status_code}: {r.text[:300]}")
        return r.json()["choices"][0]["message"]["content"] or ""

    def health_check(self) -> bool:
        import requests
        try:
            requests.get(f"{self.base_url}/models", timeout=3,
                         headers={"Authorization": f"Bearer {self.api_key}"})
            return True
        except Exception as e:
            print(f"[VLM] Server not reachable at {self.base_url}: {e}")
            return False

    def __repr__(self):
        return f"<OpenAICompatBackend model={self.model} url={self.base_url}>"


################################################################################
# 3) Hugging Face Transformers (in-process, CPU or GPU)
################################################################################
class TransformersBackend(VLMBackend):
    name = "transformers"

    def __init__(self, model: str = DEFAULT_HF_MODEL, device: str = "auto",
                 dtype: str = "auto", **kw):
        super().__init__(**kw)
        import torch
        from transformers import AutoProcessor
        try:
            from transformers import AutoModelForImageTextToText as AutoVLM
        except ImportError:  # very recent transformers releases
            from transformers import AutoModelForMultimodalLM as AutoVLM

        if device == "auto":
            if torch.cuda.is_available():
                device = "cuda"
            elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        if dtype == "auto":
            torch_dtype = torch.bfloat16 if device in ("cuda", "mps") else torch.float32
        else:
            torch_dtype = getattr(torch, dtype)

        print(f"[VLM] Loading {model} on {device} ({torch_dtype}) ...")
        self.model_id = model
        self.device = device
        self.processor = AutoProcessor.from_pretrained(model)
        self.model = AutoVLM.from_pretrained(model, dtype=torch_dtype).to(device).eval()
        self._torch = torch

    def _generate(self, prompt, images, system, json_mode):
        torch = self._torch
        if json_mode:
            prompt = prompt + "\nAnswer with a single valid JSON object only."
        content = [{"type": "image", "image": im} for im in images]
        content.append({"type": "text", "text": prompt})
        messages = []
        if system:
            messages.append({"role": "system", "content": [{"type": "text", "text": system}]})
        messages.append({"role": "user", "content": content})

        template_kw = dict(add_generation_prompt=True, tokenize=True,
                           return_dict=True, return_tensors="pt")
        try:
            inputs = self.processor.apply_chat_template(messages, enable_thinking=False, **template_kw)
        except TypeError:
            inputs = self.processor.apply_chat_template(messages, **template_kw)
        inputs = inputs.to(self.device)

        gen_kw = dict(max_new_tokens=self.max_new_tokens)
        if self.temperature > 0:
            gen_kw.update(do_sample=True, temperature=self.temperature, top_p=0.8, top_k=20)
        else:
            gen_kw.update(do_sample=False)
        with torch.inference_mode():
            out = self.model.generate(**inputs, **gen_kw)
        new_tokens = out[0, inputs["input_ids"].shape[1]:]
        return self.processor.decode(new_tokens, skip_special_tokens=True)

    def __repr__(self):
        return f"<TransformersBackend model={self.model_id} device={self.device}>"


################################################################################
# 4) Mock backend (no model): for unit tests and dry runs of the pipeline
################################################################################
class MockBackend(VLMBackend):
    name = "mock"

    def __init__(self, response: Optional[str] = None, **kw):
        super().__init__(**kw)
        self.response = response
        self.calls = []

    def _generate(self, prompt, images, system, json_mode):
        self.calls.append({"prompt": prompt, "n_images": len(images), "system": system})
        if self.response is not None:
            return self.response
        if prompt.startswith("Label this image"):
            return json.dumps({"scene": "corridor", "lighting": "normal", "main_obstacle": "door",
                               "obstacle_position": "center", "obstacle_distance": "near",
                               "collision_risk": True, "people_present": False,
                               "caption": "A door blocks the corridor."})
        if prompt.startswith("Is there an obstacle"):
            return json.dumps({"collision": True, "reason": "door ahead"})
        if json_mode or "JSON" in prompt:
            return json.dumps({
                "scene": "indoor corridor",
                "description": "A corridor with a door on the left and a box ahead.",
                "obstacles": [{"name": "box", "position": "center", "distance": "near"}],
                "free_space": "right",
                "path_clear": False,
                "suggested_action": "turn_right",
                "goal_visible": False,
                "goal_direction": "unknown",
                "confidence": 0.6,
            })
        return "A grayscale indoor scene seen from a nano-drone."


################################################################################
# Factory
################################################################################
def create_backend(name: str = "ollama", model: Optional[str] = None, **kw) -> VLMBackend:
    """Create a VLM backend by name.

    name: ollama | transformers | hf | openai | llamacpp | vllm | lmstudio | mock
    """
    name = name.lower()
    if name == "ollama":
        return OllamaBackend(model=model or DEFAULT_OLLAMA_MODEL, **_pick(kw, "host", "timeout", "keep_alive"), **_common(kw))
    if name in ("transformers", "hf", "huggingface"):
        return TransformersBackend(model=model or DEFAULT_HF_MODEL, **_pick(kw, "device", "dtype"), **_common(kw))
    if name in ("openai", "llamacpp", "llama.cpp", "vllm", "sglang", "lmstudio"):
        defaults = {"llamacpp": "http://localhost:8080/v1", "llama.cpp": "http://localhost:8080/v1",
                    "lmstudio": "http://localhost:1234/v1", "sglang": "http://localhost:30000/v1"}
        if "base_url" not in kw or kw.get("base_url") is None:
            kw["base_url"] = defaults.get(name, "http://localhost:8000/v1")
        return OpenAICompatBackend(model=model or DEFAULT_HF_MODEL, **_pick(kw, "base_url", "api_key", "timeout"), **_common(kw))
    if name == "mock":
        return MockBackend(**_pick(kw, "response"), **_common(kw))
    raise ValueError(f"Unknown VLM backend '{name}'")


def _pick(kw, *keys):
    return {k: kw[k] for k in keys if k in kw and kw[k] is not None}


def _common(kw):
    return _pick(kw, "max_new_tokens", "temperature", "image_max_side", "json_mode")


def add_backend_args(parser):
    """Add the common VLM command line arguments to an argparse parser."""
    g = parser.add_argument_group("VLM (Qwen3.5-0.8B)")
    g.add_argument("--backend", default="ollama",
                   choices=["ollama", "transformers", "openai", "llamacpp", "vllm", "sglang", "lmstudio", "mock"],
                   help="Where the VLM runs (default: ollama)")
    g.add_argument("--vlm_model", default=None,
                   help=f"Model name. Default: '{DEFAULT_OLLAMA_MODEL}' for ollama, '{DEFAULT_HF_MODEL}' otherwise")
    g.add_argument("--ollama_host", default="http://localhost:11434")
    g.add_argument("--base_url", default=None, help="OpenAI-compatible server URL, e.g. http://localhost:8000/v1")
    g.add_argument("--api_key", default="EMPTY")
    g.add_argument("--vlm_device", default="auto", help="transformers backend: cpu | cuda | mps | auto")
    g.add_argument("--max_new_tokens", type=int, default=256)
    g.add_argument("--temperature", type=float, default=0.2)
    g.add_argument("--image_max_side", type=int, default=448, help="Resize frames before sending them to the VLM")
    return parser


def backend_from_args(args) -> VLMBackend:
    return create_backend(
        args.backend, model=args.vlm_model, host=args.ollama_host, base_url=args.base_url,
        api_key=args.api_key, device=args.vlm_device, max_new_tokens=args.max_new_tokens,
        temperature=args.temperature, image_max_side=args.image_max_side)
