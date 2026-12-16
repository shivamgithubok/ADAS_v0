"""Background caller. The 30 Hz perception loop only drops off the latest frame.

One request at a time. A file source sends the path and the playback clock, so
Thor reads the frames itself. A live camera uploads a 1.5 s clip built from
four front frames.
"""

from __future__ import annotations

import tempfile
import threading
import time
from pathlib import Path
from typing import Optional

import numpy as np

from src.planning.planner import PlanResult
from src.planning.qwen_drive.adapt import qwen_to_plan
from src.planning.qwen_drive.client import QwenDriveClient, QwenDriveError
from src.planning.qwen_drive.clip import write_clip
from src.planning.qwen_drive.config import QwenDriveConfig

_LIVE_WIDTH = 640


class QwenDriveBridge:
    def __init__(self, cfg: Optional[QwenDriveConfig] = None, client: Optional[QwenDriveClient] = None):
        self.cfg = cfg or QwenDriveConfig.from_env()
        self.client = client or QwenDriveClient(self.cfg)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._mode = ""
        self._video = ""
        self._t: Optional[float] = None
        self._speed: Optional[float] = None
        self._live: list[np.ndarray] = []
        self._live_at = 0.0
        self._plan: Optional[PlanResult] = None
        self._plan_at = 0.0
        self._state = "starting"
        self._detail = ""
        self._reasoning = ""
        self._logged = False

    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="qwen-drive", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        thread = self._thread
        if thread is not None:
            thread.join(timeout=2.0)
        self._thread = None

    def note_file(self, video: str, t_s: Optional[float], speed_mps: Optional[float]) -> None:
        with self._lock:
            self._mode = "file"
            self._video = str(video)
            self._t = None if t_s is None else float(t_s)
            self._speed = None if speed_mps is None else float(speed_mps)

    def note_live(self, frame_bgr: np.ndarray, speed_mps: Optional[float]) -> None:
        """Keep a front frame every ``live_sample_s``. Four of them cover 1.5 s."""
        now = time.monotonic()
        with self._lock:
            self._mode = "live"
            self._speed = None if speed_mps is None else float(speed_mps)
            if self._live and (now - self._live_at) < self.cfg.live_sample_s:
                return
            height = max(1, int(round(_LIVE_WIDTH * frame_bgr.shape[0] / frame_bgr.shape[1])))
            small = frame_bgr
            if frame_bgr.shape[1] != _LIVE_WIDTH:
                import cv2
                small = cv2.resize(frame_bgr, (_LIVE_WIDTH, height))
            self._live.append(np.ascontiguousarray(small))
            self._live = self._live[-4:]
            self._live_at = now

    def current_plan(self) -> Optional[PlanResult]:
        """The latest path, or None once it is older than ``stale_s``."""
        with self._lock:
            if self._plan is None or not self._plan.valid:
                return None
            if (time.monotonic() - self._plan_at) > self.cfg.stale_s:
                return None
            return self._plan

    def snapshot(self) -> dict:
        with self._lock:
            age = None if self._plan_at <= 0 else round(time.monotonic() - self._plan_at, 1)
            state = self._state
            if state == "ok" and age is not None and age > self.cfg.stale_s:
                state = "stale"
            return {
                "state": state,
                "detail": self._detail,
                "reasoning": self._reasoning,
                "age_s": age,
            }

    def _loop(self) -> None:
        while not self._stop.is_set():
            if not self._check_health():
                if self._stop.wait(2.0):
                    return
                continue
            mode, video, t_s, speed, frames = self._take()
            if mode == "":
                if self._stop.wait(0.2):
                    return
                continue
            try:
                if mode == "file":
                    if t_s is None or t_s < 1.5:
                        self._set_state("waiting", "need 1.5 s of video")
                        if self._stop.wait(0.3):
                            return
                        continue
                    body = self.client.predict_file(video, t_s, speed, self.cfg.nav)
                else:
                    if len(frames) < 4:
                        self._set_state("waiting", "need 1.5 s of camera")
                        if self._stop.wait(0.3):
                            return
                        continue
                    body = self._post_clip(frames, speed)
            except QwenDriveError as exc:
                self._set_state("error", exc.detail)
                self._log(exc.detail)
                if self._stop.wait(1.0):
                    return
                continue
            except Exception as exc:
                self._set_state("error", str(exc))
                self._log(str(exc))
                if self._stop.wait(1.0):
                    return
                continue
            plan = qwen_to_plan(body)
            reasoning = str(body.get("reasoning") or "").strip()
            with self._lock:
                self._plan = plan
                self._plan_at = time.monotonic()
                self._reasoning = reasoning
                self._state = "ok" if plan.valid else "error"
                self._detail = "" if plan.valid else (plan.reason or "no path")
            self._log(
                f"ok {body.get('latency_ms', '?')} ms · {plan.text if plan.valid else plan.reason}"
            )

    def _post_clip(self, frames: list[np.ndarray], speed: Optional[float]) -> dict:
        handle = tempfile.NamedTemporaryFile(prefix="qwen-live-", suffix=".mp4", delete=False)
        handle.close()
        path = Path(handle.name)
        try:
            write_clip(frames, path, self.cfg.live_clip_fps)
            return self.client.predict_clip(path, speed, self.cfg.nav)
        finally:
            path.unlink(missing_ok=True)

    def _check_health(self) -> bool:
        try:
            body = self.client.health()
        except QwenDriveError as exc:
            self._set_state("offline", exc.detail)
            self._log(exc.detail)
            return False
        if not body.get("model_loaded", False):
            self._set_state("offline", "model is not loaded")
            return False
        return True

    def _take(self):
        with self._lock:
            return self._mode, self._video, self._t, self._speed, list(self._live)

    def _set_state(self, state: str, detail: str) -> None:
        with self._lock:
            self._state = state
            self._detail = detail

    def _log(self, message: str) -> None:
        # The first failure is enough. Later replies still print when they succeed.
        if message.startswith("ok "):
            print(f"[Qwen-Drive] {message}", flush=True)
            self._logged = False
            return
        if self._logged:
            return
        print(f"[Qwen-Drive] {message}", flush=True)
        self._logged = True
