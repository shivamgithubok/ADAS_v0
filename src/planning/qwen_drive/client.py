"""HTTP client for the monocular Qwen-Drive server.

    GET  {base}/health
    POST {base}/predict     JSON {"video", "t", "ego_speed", "nav"}
                            or multipart field "video" plus the same query fields
"""

from __future__ import annotations

import json
import uuid
import urllib.error
import urllib.request
from pathlib import Path
from typing import Optional

from src.planning.qwen_drive.config import QwenDriveConfig


class QwenDriveError(RuntimeError):
    def __init__(self, status: int, detail: str):
        super().__init__(detail)
        self.status = status
        self.detail = detail


class QwenDriveClient:
    def __init__(self, cfg: Optional[QwenDriveConfig] = None):
        self.cfg = cfg or QwenDriveConfig.from_env()

    def health(self) -> dict:
        return self._json("GET", "/health", timeout=self.cfg.health_timeout_s)

    def predict_file(
        self,
        video: str | Path,
        t: Optional[float],
        ego_speed: Optional[float],
        nav: Optional[int] = None,
    ) -> dict:
        """The server opens this path itself. Same machine, or a shared disk."""
        body = self._motion(t, ego_speed, nav)
        body["video"] = str(Path(video).expanduser().resolve())
        return self._json("POST", "/predict", body, timeout=self.cfg.timeout_s)

    def predict_clip(
        self,
        clip: str | Path,
        ego_speed: Optional[float],
        nav: Optional[int] = None,
    ) -> dict:
        """Upload a short front-camera clip. ``t`` is the end of the file."""
        path = Path(clip)
        raw = path.read_bytes()
        if not raw:
            raise QwenDriveError(422, "clip is empty")
        boundary = "qwen" + uuid.uuid4().hex
        filename = path.name if path.suffix else "clip.mp4"
        head = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="video"; filename="{filename}"\r\n'
            "Content-Type: video/mp4\r\n\r\n"
        ).encode("utf-8")
        tail = f"\r\n--{boundary}--\r\n".encode("utf-8")
        payload = head + raw + tail
        query = self._query(None, ego_speed, nav)
        url = self.cfg.base_url + "/predict" + (("?" + query) if query else "")
        request = urllib.request.Request(
            url,
            data=payload,
            method="POST",
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        )
        return self._read(request, self.cfg.timeout_s)

    def _motion(self, t, ego_speed, nav) -> dict:
        body = {"nav": self.cfg.nav if nav is None else int(nav), "num_samples": self.cfg.num_samples}
        if t is not None:
            body["t"] = round(float(t), 3)
        if ego_speed is not None:
            body["ego_speed"] = round(max(0.0, min(50.0, float(ego_speed))), 3)
        return body

    def _query(self, t, ego_speed, nav) -> str:
        from urllib.parse import urlencode
        return urlencode(self._motion(t, ego_speed, nav))

    def _json(self, method: str, path: str, body: Optional[dict] = None, timeout: float = 10.0) -> dict:
        data = None if body is None else json.dumps(body).encode("utf-8")
        headers = {} if data is None else {"Content-Type": "application/json"}
        request = urllib.request.Request(
            self.cfg.base_url + path, data=data, method=method, headers=headers,
        )
        return self._read(request, timeout)

    def _read(self, request: urllib.request.Request, timeout: float) -> dict:
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                raw = response.read()
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            try:
                parsed = json.loads(detail)
                detail = str(parsed.get("detail") or parsed.get("error") or detail)
            except json.JSONDecodeError:
                pass
            raise QwenDriveError(int(exc.code), detail.strip() or f"HTTP {exc.code}") from exc
        except urllib.error.URLError as exc:
            raise QwenDriveError(0, f"Qwen-Drive unreachable: {exc.reason}") from exc
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError as exc:
            raise QwenDriveError(0, "Qwen-Drive returned non-JSON") from exc
        if not isinstance(parsed, dict):
            raise QwenDriveError(0, "Qwen-Drive returned a non-object")
        return parsed
