"""Drawing the plan: front-camera overlay (OpenCV) and 3D-scene segment rows.

Both views take the plan in the ego ground frame and project it with the same
machinery the lane lines already use, so the path sits on the painted lanes:

* front view: ``decode_lane_pixels`` (OpenLane P) then ``frame_transform``
  back to source pixels, exactly like the lane strokes;
* 3D scene: segment rows in the format ``BevScene.qml``'s segment pools read
  (``x``, ``z``, ``yaw``, ``len``, ``w``), built by the scene driver's own
  ``_poly_segments`` so they share the render frame.
"""

from __future__ import annotations

from typing import Callable, List, Optional

import cv2
import numpy as np

from src.inference.postprocess import decode_lane_pixels
from src.planning.planner import LEVEL_CAUTION, LEVEL_WARNING, PlanResult

# BGR. Teal = planned safe path, amber = caution, red = no safe path.
PLAN_BGR = {1: (160, 205, 40), 2: (40, 190, 255), 3: (90, 70, 255)}
ALT_BGR = (150, 200, 150)
FRONT_MIN_Y_M = 4.0          # the camera cannot see the road closer than this
FRONT_FILL_ALPHA = 0.30
EGO_HALF_WIDTH_M = 0.95


def _project(points_xy: np.ndarray, P_matrix, frame_transform, w_img, h_img):
    """(M, 2) ground points -> list of source pixels, near to far."""
    pts = np.asarray(points_xy, dtype=np.float64)
    pts = pts[pts[:, 1] >= FRONT_MIN_Y_M]
    if len(pts) < 2:
        return []
    pts3 = np.column_stack([pts[:, 0], pts[:, 1], np.zeros(len(pts))])
    uv = decode_lane_pixels(pts3, P_matrix, flat_ground=True, max_y_m=200.0)
    if len(uv) < 2:
        return []
    uv = np.asarray(uv, dtype=np.float64)
    if frame_transform is not None:
        uv = np.asarray(frame_transform.model_to_source(uv), dtype=np.float64)
    else:
        uv[:, 0] *= w_img / 480.0
        uv[:, 1] *= h_img / 360.0
    ok = np.isfinite(uv).all(axis=1)
    return [(int(round(u)), int(round(v))) for u, v in uv[ok]]


def _ribbon(path_xy: np.ndarray, half_w: float):
    """Left and right edges of a band of width 2*half_w along a path."""
    d = np.gradient(path_xy, axis=0)
    n = np.linalg.norm(d, axis=1, keepdims=True)
    d = d / np.maximum(n, 1e-6)
    normal = np.column_stack([d[:, 1], -d[:, 0]])     # right-hand normal
    return path_xy - half_w * normal, path_xy + half_w * normal


def _densify(path_xy: np.ndarray, start_y: float, n: int = 24) -> np.ndarray:
    """Resample a path from start_y to its end so the projection looks smooth."""
    y = path_xy[:, 1]
    if y[-1] <= start_y + 0.5:
        return path_xy[:0]
    ys = np.linspace(max(start_y, y[0]), y[-1], n)
    xs = np.interp(ys, y, path_xy[:, 0])
    return np.column_stack([xs, ys])


def draw_plan_front(img: np.ndarray, plan: Optional[PlanResult], P_matrix,
                    frame_transform=None, show_alternatives: bool = True) -> np.ndarray:
    """Draw the planned path (and a few safe alternatives) on the camera frame."""
    if plan is None or not plan.valid or plan.path is None:
        return img
    h, w = img.shape[:2]
    # Start the path at the car: prepend the origin so the band reaches the bumper.
    path = np.vstack([[0.0, 0.0], plan.path[:, :2]])
    dense = _densify(path, FRONT_MIN_Y_M)
    if len(dense) < 2:
        return img
    color = PLAN_BGR.get(int(plan.level), PLAN_BGR[1])

    if show_alternatives:
        for alt in plan.alternatives:
            pix = _project(_densify(np.vstack([[0.0, 0.0], alt]), FRONT_MIN_Y_M),
                           P_matrix, frame_transform, w, h)
            if len(pix) >= 2:
                cv2.polylines(img, [np.array(pix, np.int32)], False, ALT_BGR, 1, cv2.LINE_AA)

    left, right = _ribbon(dense, EGO_HALF_WIDTH_M)
    lp = _project(left, P_matrix, frame_transform, w, h)
    rp = _project(right, P_matrix, frame_transform, w, h)
    if len(lp) >= 2 and len(rp) >= 2:
        overlay = img.copy()
        poly = np.array(lp + rp[::-1], np.int32)
        cv2.fillPoly(overlay, [poly], color, cv2.LINE_AA)
        cv2.addWeighted(overlay, FRONT_FILL_ALPHA, img, 1.0 - FRONT_FILL_ALPHA, 0, img)
        cv2.polylines(img, [np.array(lp, np.int32)], False, color, 1, cv2.LINE_AA)
        cv2.polylines(img, [np.array(rp, np.int32)], False, color, 1, cv2.LINE_AA)
    cp = _project(dense, P_matrix, frame_transform, w, h)
    if len(cp) >= 2:
        cv2.polylines(img, [np.array(cp, np.int32)], False, color, 2, cv2.LINE_AA)
    _draw_chip(img, plan, color)
    return img


def _draw_chip(img, plan: PlanResult, color):
    """Small label at the bottom centre: decision, safe-template count, scene."""
    h, w = img.shape[:2]
    text = f"PLAN  {plan.text}   safe {plan.n_safe}/{plan.n_total}"
    if plan.scene_label and plan.scene_label != "clear":
        text += f"   scene: {plan.scene_label}"
    scale = max(0.45, min(0.8, w / 1600.0))
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x0 = (w - tw) // 2 - 10
    y0 = h - th - base - 22
    x1, y1 = x0 + tw + 20, y0 + th + base + 12
    chip = img.copy()
    cv2.rectangle(chip, (x0, y0), (x1, y1), (20, 20, 24), -1)
    cv2.addWeighted(chip, 0.6, img, 0.4, 0, img)
    cv2.rectangle(img, (x0, y0), (x1, y1), color, 1, cv2.LINE_AA)
    cv2.putText(img, text, (x0 + 10, y1 - base - 6), cv2.FONT_HERSHEY_SIMPLEX,
                scale, (240, 240, 240), 1, cv2.LINE_AA)


# ------------------------------------------------------------------- 3D scene
def scene_rows(plan: Optional[PlanResult], to_render_x: Callable[[float, float], float],
               poly_segments: Callable, start_y: float = 5.0,
               main_width: float = 0.32, band_width: float = 1.9,
               alt_width: float = 0.10, max_alts: int = 5):
    """Segment rows for BevScene.qml: (path line, path band, alternatives).

    ``to_render_x`` maps an ego-frame point to the scene's render x (heading
    removed); ``poly_segments`` is the scene driver's segment builder.
    """
    if plan is None or not plan.valid or plan.path is None:
        return [], [], []

    def rows(path_xy, width, segs):
        dense = _densify(np.vstack([[0.0, 0.0], path_xy]), start_y, n=32)
        if len(dense) < 2:
            return []
        xs = np.array([to_render_x(x, y) for x, y in dense])
        return poly_segments(dense[:, 1], xs, width, max_segs=segs, y_min=start_y)

    line = rows(plan.path[:, :2], main_width, 14)[:16]
    band = rows(plan.path[:, :2], band_width, 14)[:16]
    alts: List[dict] = []
    for alt in plan.alternatives[:max_alts]:
        alts.extend(rows(alt, alt_width, 6)[:6])
    return line, band, alts[:30]


def level_for_scene(plan: Optional[PlanResult]) -> int:
    """0 hidden, 1 safe, 2 caution, 3 warning (BevScene colour index)."""
    if plan is None or not plan.valid:
        return 0
    return int(min(LEVEL_WARNING, max(1, plan.level)))


__all__ = ["draw_plan_front", "scene_rows", "level_for_scene", "LEVEL_CAUTION"]
