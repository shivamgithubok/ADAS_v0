"""Traffic-light colour, camera overlay, and detector class split.

Run:  python -m pytest -q tests/test_traffic_light.py
"""

import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.inference.object_detector import (  # noqa: E402
    TRAFFIC_CLASSES,
    VEHICLE_CLASSES,
    YOLO_CLASSES,
    classify_traffic_light,
    select_traffic_light,
)
from src.utils.split_visualization import draw_yolo_traffic  # noqa: E402


def _lamp(bgr, size=40):
    img = np.zeros((size, size, 3), np.uint8)
    img[:] = bgr
    return img


def test_traffic_classes_stay_out_of_the_vehicle_tracker():
    assert set(TRAFFIC_CLASSES) == {9, 11}
    assert set(VEHICLE_CLASSES).isdisjoint(TRAFFIC_CLASSES)
    assert YOLO_CLASSES[9] == "traffic light"
    assert YOLO_CLASSES[11] == "stop sign"


def test_classify_reads_red_yellow_and_green_lamps():
    assert classify_traffic_light(_lamp((0, 0, 255)), (0, 0, 40, 40)) == "red"
    assert classify_traffic_light(_lamp((0, 220, 255)), (0, 0, 40, 40)) == "yellow"
    assert classify_traffic_light(_lamp((0, 220, 0)), (0, 0, 40, 40)) == "green"


def test_classify_unknown_when_the_box_has_no_lit_lamp():
    dark = np.zeros((40, 40, 3), np.uint8)
    assert classify_traffic_light(dark, (0, 0, 40, 40)) == "unknown"
    assert classify_traffic_light(None, (0, 0, 10, 10)) == "unknown"
    assert classify_traffic_light(dark, (5, 5, 5, 20)) == "unknown"
    assert classify_traffic_light(dark, (-20, -20, -4, -4)) == "unknown"


def test_classify_uses_the_box_on_the_full_frame():
    frame = np.zeros((80, 120, 3), np.uint8)
    frame[10:40, 70:100] = (0, 0, 255)
    assert classify_traffic_light(frame, (70, 10, 100, 40)) == "red"
    assert classify_traffic_light(frame, (0, 0, 30, 30)) == "unknown"


def test_overlay_labels_light_state_and_stop_sign():
    frame = np.zeros((120, 200, 3), np.uint8)
    drawn = draw_yolo_traffic(
        frame,
        [
            {"class": "traffic light", "light": "red", "bbox": [20, 30, 50, 90]},
            {"class": "stop sign", "bbox": [120, 40, 170, 90]},
            {"class": "car", "bbox": [10, 10, 30, 30]},
        ],
    )
    assert drawn is frame
    # Red chip and box, not the untouched car region.
    assert tuple(int(v) for v in drawn[30, 20]) == (40, 40, 255)
    assert tuple(int(v) for v in drawn[40, 120]) == (40, 40, 255)
    assert tuple(int(v) for v in drawn[10, 10]) == (0, 0, 0)
    # A lamp with no colour stays a grey "TRAFFIC LIGHT" box.
    grey = draw_yolo_traffic(
        np.zeros((80, 80, 3), np.uint8),
        [{"class": "traffic light", "light": "unknown", "bbox": [10, 20, 40, 60]}],
    )
    assert tuple(int(v) for v in grey[20, 10]) == (180, 180, 180)


def test_gauge_lamp_uses_the_light_nearest_the_centre():
    lights = [
        {"class": "traffic light", "light": "red", "conf": 0.9, "bbox": [10, 10, 30, 40]},
        {"class": "traffic light", "light": "green", "conf": 0.4, "bbox": [470, 180, 500, 220]},
        {"class": "stop sign", "bbox": [480, 200, 520, 260]},
    ]
    assert select_traffic_light(lights, 960) == "green"
    assert select_traffic_light([], 960) == ""
    assert select_traffic_light(
        [{"class": "traffic light", "bbox": [100, 10, 120, 40]}], 960
    ) == "unknown"


def test_overlay_ignores_empty_input():
    assert draw_yolo_traffic(None, [{"class": "stop sign", "bbox": [0, 0, 4, 4]}]) is None
    frame = np.zeros((8, 8, 3), np.uint8)
    assert draw_yolo_traffic(frame, []) is frame
    assert draw_yolo_traffic(frame, None) is frame
