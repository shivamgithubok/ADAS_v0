"""Where the monocular Qwen-Drive server lives, and how often we ask it."""

from __future__ import annotations

import os
from dataclasses import dataclass


def qwen_enabled() -> bool:
    """On unless ADAS_QWEN=0. A dead server only changes the bottom line."""
    return os.environ.get("ADAS_QWEN", "1").strip().lower() not in ("0", "off", "false", "no")


@dataclass(frozen=True)
class QwenDriveConfig:
    base_url: str = "http://127.0.0.1:8000"
    # Reasoning on a 4B model can take well over a second. One call at a time.
    timeout_s: float = 120.0
    health_timeout_s: float = 2.0
    # A 4-sample reply takes about 16 s. Keep the path up until the next one.
    stale_s: float = 45.0
    num_samples: int = 4
    nav: int = 0
    # Live camera: sample the front image on this spacing, then pack 1.5 s.
    live_sample_s: float = 0.5
    live_clip_fps: float = 10.0

    @classmethod
    def from_env(cls) -> "QwenDriveConfig":
        url = os.environ.get("ADAS_QWEN_URL", "http://127.0.0.1:8000").strip().rstrip("/")
        samples = int(os.environ.get("ADAS_QWEN_SAMPLES", "4") or 4)
        nav = int(os.environ.get("ADAS_QWEN_NAV", "0") or 0)
        return cls(
            base_url=url or "http://127.0.0.1:8000",
            num_samples=min(8, max(1, samples)),
            nav=min(2, max(0, nav)),
        )
