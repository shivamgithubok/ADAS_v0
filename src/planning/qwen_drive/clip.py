"""Pack four front frames into a short file the monocular server can sample.

The server reads t-1.5 s, t-1.0 s, t-0.5 s and t, using the file's fps. A
10 fps clip with each live sample repeated five times puts those four
timestamps on the four frames we actually captured.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from src.planning.qwen_drive.config import QwenDriveConfig


def frames_for_clip(samples: list[np.ndarray], repeats: int = 5) -> list[np.ndarray]:
    """Four images -> 16 frames. Index 0, 5, 10, 15 are the real samples."""
    if len(samples) != 4:
        raise ValueError(f"need 4 front frames, got {len(samples)}")
    frames: list[np.ndarray] = []
    for image in samples[:3]:
        frames.extend([image] * repeats)
    frames.append(samples[3])
    return frames


def write_clip(samples: list[np.ndarray], path: str | Path, fps: float) -> Path:
    path = Path(path)
    frames = frames_for_clip(samples)
    height, width = frames[0].shape[:2]
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"could not write {path}")
    try:
        for frame in frames:
            if frame.shape[1] != width or frame.shape[0] != height:
                frame = cv2.resize(frame, (width, height))
            writer.write(frame)
    finally:
        writer.release()
    return path


def live_clip_fps(cfg: QwenDriveConfig) -> float:
    return float(cfg.live_clip_fps)
