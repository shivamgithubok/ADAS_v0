"""Read the Anchor3DLane category head that postprocess currently ignores.

The engine writes 21 logits after the geometry block. Index 0 is background
(the existence score is ``1 - P(0)``). The category id is ``argmax(logits[1:]) + 1``,
which is how Anchor3DLane writes OpenLane categories. Their converter folds
right-curbside (21) into left-curbside (20), so id 20 is either road edge.
Ids 1–12 are painted markings. Ids 13–19 have no training label.
"""

from __future__ import annotations

import numpy as np

ANCHOR_LEN = 20

# OpenLane ids. 20 is both curbsides after Anchor3DLane's 21 → 20 merge.
CATEGORY_NAME = {
    0: "background",
    1: "white-dash",
    2: "white-solid",
    3: "double-white-dash",
    4: "double-white-solid",
    5: "white-ldash-rsolid",
    6: "white-lsolid-rdash",
    7: "yellow-dash",
    8: "yellow-solid",
    9: "double-yellow-dash",
    10: "double-yellow-solid",
    11: "yellow-ldash-rsolid",
    12: "yellow-lsolid-rdash",
    20: "curbside",
}

MARKING_IDS = frozenset(range(1, 13))
CURBSIDE_ID = 20


def category_from_logits(logits) -> tuple[int, float]:
    """Return ``(openlane_id, probability)`` from one softmax row."""
    logits = np.asarray(logits, dtype=np.float64).reshape(-1)
    if logits.size < 2:
        return 0, 0.0
    cid = int(np.argmax(logits[1:])) + 1
    prob = float(logits[cid]) if cid < logits.size else 0.0
    return cid, prob


def category_name(category_id: int) -> str:
    return CATEGORY_NAME.get(int(category_id), f"unused-{int(category_id)}")


def role_of(category_id: int) -> str:
    """``marking`` (paint), ``road_edge`` (curbside), or ``other``."""
    cid = int(category_id)
    if cid in MARKING_IDS:
        return "marking"
    if cid == CURBSIDE_ID:
        return "road_edge"
    return "other"


def proposal_logits(proposal) -> np.ndarray:
    start = 5 + 3 * ANCHOR_LEN
    return np.asarray(proposal[start:], dtype=np.float64)


def proposal_category(proposal) -> tuple[int, float, str]:
    """``(openlane_id, probability, role)`` for one decoded proposal."""
    cid, prob = category_from_logits(proposal_logits(proposal))
    return cid, prob, role_of(cid)


def proposal_mean_x(proposal) -> float | None:
    xs = np.asarray(proposal[5 : 5 + ANCHOR_LEN], dtype=np.float64)
    vis = np.asarray(proposal[5 + 2 * ANCHOR_LEN : 5 + 3 * ANCHOR_LEN]) > 0
    if int(vis.sum()) < 2:
        return None
    near = vis.copy()
    if xs.shape[0] == ANCHOR_LEN:
        ys = np.array(
            [5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 100],
            dtype=np.float64,
        )
        near = vis & (ys <= 40.0)
        if int(near.sum()) < 2:
            near = vis
    return float(np.mean(xs[near]))


def keep_as_lane_mask(proposals, margin_m: float = 0.6) -> np.ndarray:
    """True for proposals that should stay in the lane list.

    A curbside is dropped only when a painted marking already lies between it
    and the camera center on the same side. A curbside that is itself the
    inner line (the head sometimes calls a centerline a curbside) is kept.
    """
    n = len(proposals)
    roles = []
    xs = []
    for proposal in proposals:
        roles.append(proposal_category(proposal)[2])
        xs.append(proposal_mean_x(proposal))
    keep = np.ones(n, dtype=bool)
    for i, (role, x) in enumerate(zip(roles, xs)):
        if role != "road_edge" or x is None:
            continue
        for role_j, x_j in zip(roles, xs):
            if role_j != "marking" or x_j is None:
                continue
            same_side = (x > 0 and x_j > 0 and x_j < x - margin_m) or (
                x < 0 and x_j < 0 and x_j > x + margin_m
            )
            if same_side:
                keep[i] = False
                break
    return keep
