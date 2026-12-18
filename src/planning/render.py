"""Drawing the plan: front-camera overlay (OpenCV) and 3D-scene segment rows.

Both views take the plan in the ego ground frame and project it with the same
machinery the lane lines already use, so the path sits on the painted lanes:

* front view: ``decode_lane_pixels`` (OpenLane P) then ``frame_transform``
  back to source pixels, exactly like the lane strokes;
* 3D scene: segment rows in the format ``BevScene.qml``'s segment pools read
  (``x``, ``z``, ``yaw``, ``len``, ``w``, optional ``a`` opacity), built by the
  scene driver's own ``_poly_segments`` so they share the render frame.

Style: one band, the width of the car, that fades out with distance. No
outlines on top of outlines, no labels on the video (the HUD shows the
decision). Alternatives are available for debugging but off by default.
"""

from __future__ import annotations

from typing import Callable, List, Optional

import cv2
import numpy as np

from src.inference import lane_filter_config as lane_cfg
from src.inference.postprocess import decode_lane_pixels
from src.planning.planner import LEVEL_CAUTION, LEVEL_WARNING, PlanResult

# BGR, matching the cluster palette: teal path, amber caution, red no safe path.
PLAN_BGR = {1: (210, 225, 56), 2: (77, 216, 255), 3: (126, 94, 255)}
ALT_BGR = (200, 200, 200)
# Model trajectory only. BGR green, distinct from the local planner's teal.
QWEN_BGR = (80, 210, 70)

# The front band starts where the lane paint does: nearer is the bonnet.
FRONT_NEAR_Y_M = float(getattr(lane_cfg, "CORRIDOR_Y_START_M", 10.0))
FRONT_HALF_WIDTH_M = 0.8       # slightly narrower than the car reads cleaner
FRONT_FILL_NEAR = 0.38         # band opacity at the near end
FRONT_EDGE_NEAR = 0.85         # edge-line opacity at the near end
FRONT_FADE_POWER = 1.4         # how quickly the band fades with distance
FRONT_SAMPLES = 28


def _project_arr(points_xy: np.ndarray, P_matrix, frame_transform, w_img, h_img) -> np.ndarray:
    """(M, 2) ground points -> (M, 2) source pixels, NaN where a point cannot be drawn."""
    pts = np.asarray(points_xy, dtype=np.float64)
    out = np.full((len(pts), 2), np.nan)
    if len(pts) == 0:
        return out
    pts3 = np.column_stack([pts[:, 0], pts[:, 1], np.zeros(len(pts))])
    uv = decode_lane_pixels(pts3, P_matrix, flat_ground=True, max_y_m=1e4)
    if len(uv) != len(pts):
        return out
    uv = np.asarray(uv, dtype=np.float64)
    if frame_transform is not None:
        uv = np.asarray(frame_transform.model_to_source(uv), dtype=np.float64)
    else:
        uv[:, 0] *= w_img / 480.0
        uv[:, 1] *= h_img / 360.0
    return uv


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


def _fade(n: int, near: float) -> np.ndarray:
    s = np.linspace(0.0, 1.0, n)
    return near * (1.0 - s) ** FRONT_FADE_POWER


def _blend_mask(img: np.ndarray, mask: np.ndarray, x0: int, y0: int, color) -> None:
    """img[roi] = img*(1-a) + color*a, with a = mask/255."""
    h, w = mask.shape
    roi = img[y0:y0 + h, x0:x0 + w]
    a = (mask.astype(np.float32) / 255.0)[..., None]
    roi[:] = (roi.astype(np.float32) * (1.0 - a)
              + np.asarray(color, np.float32)[None, None, :] * a).astype(np.uint8)


def draw_plan_front(img: np.ndarray, plan: Optional[PlanResult], P_matrix,
                    frame_transform=None, show_alternatives: bool = False) -> np.ndarray:
    """A single fading band along the planned path, the width of the car."""
    if plan is None or not plan.valid or plan.path is None:
        return img
    h, w = img.shape[:2]
    path = np.vstack([[0.0, 0.0], plan.path[:, :2]])
    dense = _densify(path, FRONT_NEAR_Y_M, FRONT_SAMPLES)
    if len(dense) < 2:
        return img
    color = PLAN_BGR.get(int(plan.level), PLAN_BGR[1])

    if show_alternatives:
        for alt in plan.alternatives:
            uv = _project_arr(_densify(np.vstack([[0.0, 0.0], alt]), FRONT_NEAR_Y_M),
                              P_matrix, frame_transform, w, h)
            uv = uv[np.isfinite(uv).all(axis=1)]
            if len(uv) >= 2:
                cv2.polylines(img, [np.round(uv).astype(np.int32)], False, ALT_BGR, 1, cv2.LINE_AA)

    left, right = _ribbon(dense, FRONT_HALF_WIDTH_M)
    lp = _project_arr(left, P_matrix, frame_transform, w, h)
    rp = _project_arr(right, P_matrix, frame_transform, w, h)
    ok = np.isfinite(lp).all(axis=1) & np.isfinite(rp).all(axis=1)
    if ok.sum() < 2:
        return img
    allp = np.vstack([lp[ok], rp[ok]])
    x0 = int(max(0, np.floor(allp[:, 0].min()) - 3))
    x1 = int(min(w, np.ceil(allp[:, 0].max()) + 4))
    y0 = int(max(0, np.floor(allp[:, 1].min()) - 3))
    y1 = int(min(h, np.ceil(allp[:, 1].max()) + 4))
    if x1 - x0 < 2 or y1 - y0 < 2:
        return img
    off = np.array([x0, y0], np.float64)

    # Fill: one quad per sample step, each a little more transparent.
    fill = np.zeros((y1 - y0, x1 - x0), np.uint8)
    alpha = _fade(len(dense), FRONT_FILL_NEAR)
    for i in range(len(dense) - 1):
        if not (ok[i] and ok[i + 1]):
            continue
        quad = np.array([lp[i], lp[i + 1], rp[i + 1], rp[i]]) - off
        val = int(round(255.0 * 0.5 * (alpha[i] + alpha[i + 1])))
        if val > 0:
            cv2.fillConvexPoly(fill, np.round(quad).astype(np.int32), val, cv2.LINE_8)
    fill = cv2.GaussianBlur(fill, (5, 5), 0)

    # Edges: thin, brighter, fading the same way.
    edge = np.zeros_like(fill)
    ealpha = _fade(len(dense), FRONT_EDGE_NEAR)
    for side in (lp, rp):
        for i in range(len(dense) - 1):
            if not (ok[i] and ok[i + 1]):
                continue
            a = tuple(np.round(side[i] - off).astype(int))
            b = tuple(np.round(side[i + 1] - off).astype(int))
            val = int(round(255.0 * ealpha[i]))
            if val > 0:
                cv2.line(edge, a, b, val, 2, cv2.LINE_AA)

    _blend_mask(img, np.maximum(fill, edge), x0, y0, color)
    return img


def draw_qwen_strip(img: np.ndarray, plan: Optional[PlanResult], P_matrix,
                    frame_transform=None) -> np.ndarray:
    """Thin green trajectory from Qwen. Not the car-width safe-place band."""
    if plan is None or not plan.valid or plan.path is None:
        return img
    h, w = img.shape[:2]
    path = np.vstack([[0.0, 0.0], plan.path[:, :2]])
    dense = _densify(path, FRONT_NEAR_Y_M, FRONT_SAMPLES)
    uv = _project_arr(dense, P_matrix, frame_transform, w, h)
    uv = uv[np.isfinite(uv).all(axis=1)]
    if len(uv) < 2:
        return img
    cv2.polylines(img, [np.round(uv).astype(np.int32)], False, QWEN_BGR, 5, cv2.LINE_AA)
    return img


# ------------------------------------------------------------------- 3D scene
def scene_rows(plan: Optional[PlanResult], to_render_x: Callable[[float, float], float],
               poly_segments: Callable, start_y: float = 5.0,
               main_width: float = 0.20, band_width: float = 1.7,
               alt_width: float = 0.08, max_alts: int = 0):
    """Segment rows for BevScene.qml: (path line, path band, alternatives).

    Each row carries ``a``, an opacity multiplier that fades the path out with
    distance. ``to_render_x`` maps an ego-frame point to the scene's render x
    (heading removed); ``poly_segments`` is the scene driver's segment builder.
    """
    if plan is None or not plan.valid or plan.path is None:
        return [], [], []

    def rows(path_xy, width, segs, near_a=1.0, far_a=0.12):
        dense = _densify(np.vstack([[0.0, 0.0], path_xy]), start_y, n=32)
        if len(dense) < 2:
            return []
        xs = np.array([to_render_x(x, y) for x, y in dense])
        out = poly_segments(dense[:, 1], xs, width, max_segs=segs, y_min=start_y)
        n = max(1, len(out) - 1)
        for i, r in enumerate(out):
            r["a"] = round(near_a + (far_a - near_a) * (i / n) ** 1.2, 3)
        return out

    line = rows(plan.path[:, :2], main_width, 14)[:16]
    band = rows(plan.path[:, :2], band_width, 14, far_a=0.0)[:16]
    alts: List[dict] = []
    for alt in plan.alternatives[:max_alts]:
        alts.extend(rows(alt, alt_width, 6, near_a=0.6, far_a=0.0)[:6])
    return line, band, alts[:30]


def level_for_scene(plan: Optional[PlanResult]) -> int:
    """0 hidden, 1 safe, 2 caution, 3 warning (BevScene colour index)."""
    if plan is None or not plan.valid:
        return 0
    return int(min(LEVEL_WARNING, max(1, plan.level)))


def plan_replaces_corridor(plan: Optional[PlanResult], shown: bool) -> bool:
    """When the plan is drawn, it is the drivable surface; the old corridor fill is not."""
    return bool(shown and plan is not None and plan.valid and plan.path is not None)


__all__ = ["draw_plan_front", "draw_qwen_strip", "scene_rows", "level_for_scene",
           "plan_replaces_corridor", "LEVEL_CAUTION"]
