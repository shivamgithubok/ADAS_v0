"""Qwen-Drive client for the monocular cluster.

The Thor process (scripts/serve.py) accepts one front-camera video, copies that
view into the three cameras the model reads, and returns reasoning plus
trajectories. This package turns that reply into a PlanResult the bird's-eye
view and the front camera already know how to draw.

Advisory only. The cluster stays SAE Level 0.
"""

from src.planning.qwen_drive.adapt import qwen_to_plan
from src.planning.qwen_drive.bridge import QwenDriveBridge
from src.planning.qwen_drive.client import QwenDriveClient
from src.planning.qwen_drive.config import QwenDriveConfig, qwen_enabled

__all__ = [
    "QwenDriveBridge",
    "QwenDriveClient",
    "QwenDriveConfig",
    "qwen_enabled",
    "qwen_to_plan",
]
