"""Vision-Language Model (Qwen3.5-0.8B) integration for PULP-Dronet.

The VLM runs on the ground station and gives the drone a semantic
understanding of what it sees and where it is going, while the tiny
on-board CNN keeps control of the reactive collision avoidance.
"""

from .backends import create_backend, VLMBackend, DEFAULT_OLLAMA_MODEL, DEFAULT_HF_MODEL  # noqa: F401
from .scene import SceneUnderstanding, parse_scene  # noqa: F401
from .fusion import DronetVLMFusion, FusionConfig, FusedCommand  # noqa: F401
from .copilot import VLMCopilot  # noqa: F401
