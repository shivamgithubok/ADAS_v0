"""Qwen-Drive reply → cluster plan, and the monocular HTTP client.

Run:  python -m pytest -q tests/test_qwen_drive.py
"""

import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.planning.qwen_drive.adapt import qwen_to_plan, to_cluster_xy  # noqa: E402
from src.planning.qwen_drive.client import QwenDriveClient  # noqa: E402
from src.planning.qwen_drive.clip import frames_for_clip  # noqa: E402
from src.planning.qwen_drive.config import QwenDriveConfig  # noqa: E402


def test_forward_and_left_swap_into_the_cluster_frame():
    # Qwen: x forward, y left. Cluster: x right, y forward.
    qwen = np.array([[0.0, 0.0, 0.0], [10.0, 1.5, 0.0], [20.0, 1.5, 0.0]])
    xy = to_cluster_xy(qwen)
    assert xy.shape == (3, 2)
    assert abs(xy[1, 0] - (-1.5)) < 1e-6
    assert abs(xy[2, 1] - 20.0) < 1e-6


def test_plan_keeps_extra_samples_as_alternatives():
    straight = [[i * 2.0, 0.0, 0.0] for i in range(8)]
    nudge = [[i * 2.0, 0.4, 0.0] for i in range(8)]
    body = {
        "reasoning": "The lane ahead is clear, so hold the lane.",
        "trajectory": straight,
        "trajectories": [straight, nudge],
        "latency_ms": 840.0,
        "ego_speed": 12.0,
        "nav": 0,
    }
    plan = qwen_to_plan(body)
    assert plan.valid and plan.planner == "qwen"
    assert plan.text == "Qwen · straight"
    assert plan.explain.startswith("The lane ahead")
    assert plan.path.shape[1] == 3
    assert len(plan.alternatives) == 1
    assert abs(plan.alternatives[0][3, 0] - (-0.4)) < 1e-6
    assert plan.compute_ms == 840.0


def test_a_path_that_never_goes_forward_is_invalid():
    body = {"reasoning": "stopped", "trajectories": [[[0.0, 0.0, 0.0], [0.2, 0.0, 0.0]]]}
    plan = qwen_to_plan(body)
    assert not plan.valid
    assert plan.reason == "no forward path"
    assert plan.explain == "stopped"


def test_clip_puts_the_four_samples_on_the_server_timestamps():
    samples = [np.full((4, 4, 3), fill, np.uint8) for fill in (1, 2, 3, 4)]
    frames = frames_for_clip(samples)
    assert len(frames) == 16
    fps = 10.0
    last_t = (len(frames) - 1) / fps
    picked = []
    for offset in (1.5, 1.0, 0.5, 0.0):
        index = int(round(max(0.0, last_t - offset) * fps))
        picked.append(int(frames[index][0, 0, 0]))
    assert picked == [1, 2, 3, 4]


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        return

    def do_GET(self):
        if self.path.split("?", 1)[0] != "/health":
            self.send_error(404)
            return
        self._send({"status": "ok", "model_loaded": True, "camera": "monocular"})

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length)
        kind = self.headers.get("Content-Type", "")
        if kind.startswith("application/json"):
            body = json.loads(raw.decode("utf-8"))
            assert body["video"].endswith("clip.mp4")
            assert body["t"] == 4.0
            assert body["ego_speed"] == 10.0
        else:
            assert b"name=\"video\"" in raw
            assert "ego_speed=10" in self.path
        straight = [[float(i), 0.0, 0.0] for i in range(6)]
        self._send({
            "reasoning": "Hold the lane.",
            "trajectory": straight,
            "trajectories": [straight],
            "latency_ms": 10.0,
            "nav": 0,
            "ego_speed": 10.0,
        })

    def _send(self, body):
        raw = json.dumps(body).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


def test_client_posts_a_file_path_and_a_clip():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        port = server.server_address[1]
        client = QwenDriveClient(QwenDriveConfig(base_url=f"http://127.0.0.1:{port}", num_samples=1))
        health = client.health()
        assert health["model_loaded"] is True
        body = client.predict_file("/tmp/clip.mp4", 4.0, 10.0, 0)
        assert body["reasoning"] == "Hold the lane."
        clip = os.path.join(os.path.dirname(__file__), "_qwen_clip.bin")
        with open(clip, "wb") as handle:
            handle.write(b"not-a-real-video")
        try:
            uploaded = client.predict_clip(clip, 10.0, 0)
        finally:
            os.remove(clip)
        assert uploaded["trajectory"][5][0] == 5.0
    finally:
        server.shutdown()
        thread.join(timeout=2.0)
