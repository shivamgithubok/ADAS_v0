"""Lane-stroke paint snap: a wrong lock must not last forever (GRMN6694).

Run:  python -m pytest -q tests/test_paint_snap.py
"""

import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.utils import paint_snap as PS  # noqa: E402
from src.utils.ground_calib import GroundCalibration  # noqa: E402

CALIB = GroundCalibration.from_json(
    os.path.join(os.path.dirname(__file__), "..", "models", "calib", "GRMN6695_540p30.json"))


def stripe_frame():
    """Dark road with one painted stripe from (560, 340) to (700, 500)."""
    frame = np.full((540, 960, 3), 70, np.uint8)
    cv2.line(frame, (560, 340), (700, 500), (235, 235, 235), 4, cv2.LINE_AA)
    return frame


def stripe_pts():
    vs = np.linspace(345, 495, 10)
    us = 560 + (vs - 340) * (140 / 160)
    return [(float(u), float(v)) for u, v in zip(us, vs)]


def test_snap_finds_the_stripe():
    frame = stripe_frame()
    shifted = [(u - 25.0, v) for u, v in stripe_pts()]
    out = PS.snap_polyline_to_paint(shifted, frame, CALIB)
    err = np.mean([abs(a[0] - b[0]) for a, b in zip(out, stripe_pts())])
    assert err < 4.0


def test_one_frame_jump_is_held():
    frame = stripe_frame()
    mask = PS.lane_paint_mask(frame, CALIB)
    stab = PS.LaneDrawStabilizer()
    wrong = [(u + 80.0, v) for u, v in stripe_pts()]
    slot = {"pts": wrong, "shift_m": 0.64, "on_paint": True}
    pts, shift, _ = stab._snap_locked(stripe_pts(), slot, frame, CALIB, mask)
    assert shift == 0.64 and pts == wrong          # a single disagreeing frame is ignored


def test_persistent_disagreement_relocks():
    frame = stripe_frame()
    mask = PS.lane_paint_mask(frame, CALIB)
    stab = PS.LaneDrawStabilizer()
    wrong = [(u + 80.0, v) for u, v in stripe_pts()]
    slot = {"pts": wrong, "shift_m": 0.64, "on_paint": True}
    shift = None
    for _ in range(PS.RELOCK_FRAMES):
        _pts, shift, _ = stab._snap_locked(stripe_pts(), slot, frame, CALIB, mask)
    assert abs(shift) < 0.2, shift                 # back on the painted stripe
    assert slot["reject_n"] == 0


def test_stroke_converges_through_update():
    """End to end: a stroke locked off the paint ends up on it within a second."""
    frame = stripe_frame()
    mask = PS.lane_paint_mask(frame, CALIB)
    stab = PS.LaneDrawStabilizer()
    item = {"x": 1.8, "pts": stripe_pts(), "role": "right"}
    stab.update([item], frame, CALIB, mask)
    s = stab._slots[0]
    s["pts"] = [(u + 80.0, v) for u, v in stripe_pts()]
    s["shift_m"], s["on_paint"] = 0.64, True
    drawn = None
    for _ in range(15):                            # 1 s at 15 FPS
        drawn = stab.update([item], frame, CALIB, mask)
    u_end = np.interp(450, [p[1] for p in drawn[0]["pts"]], [p[0] for p in drawn[0]["pts"]])
    u_true = 560 + (450 - 340) * (140 / 160)
    assert abs(u_end - u_true) < 10.0, (u_end, u_true)
