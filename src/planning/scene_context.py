"""Scene context: slow, scene-level tags that make the cost map stricter.

This is where a scene classifier such as Laya plugs in. It runs at about 1 Hz
on the camera frame and answers questions like "is it raining?" or "is this a
work zone?". The planner never waits for it: it reads the latest
``SceneContext`` and scales its safety margins.

Nothing here calls Laya. ``SceneContext.from_tags`` turns plain tags (from
Laya, a rules engine, or a manual switch) into the numbers the cost map uses,
so the classifier can be added or replaced without touching the planner.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping, Optional, Union

# How much each tag widens the safety halo around other vehicles.
TAG_MARGIN = {
    "rain": 1.4,
    "wet": 1.25,
    "fog": 1.5,
    "snow": 1.6,
    "night": 1.15,
    "glare": 1.2,
    "work_zone": 1.3,
    "pedestrians": 1.3,
}
MAX_MARGIN_SCALE = 2.0


@dataclass(frozen=True)
class SceneContext:
    margin_scale: float = 1.0       # multiplies the lateral and longitudinal halo
    label: str = "clear"            # shown on the cluster
    confident: bool = True          # False: the tagger abstained, keep defaults

    @classmethod
    def from_tags(cls, tags: Union[Iterable[str], Mapping[str, bool], None],
                  confident: bool = True) -> "SceneContext":
        if not tags or not confident:
            return cls(confident=confident)
        if isinstance(tags, Mapping):
            names = [k for k, on in tags.items() if on]
        else:
            names = list(tags)
        names = [str(n).strip().lower() for n in names if str(n).strip()]
        scale = 1.0
        for n in names:
            scale *= TAG_MARGIN.get(n, 1.0)
        scale = min(MAX_MARGIN_SCALE, scale)
        label = ", ".join(names) if names else "clear"
        return cls(margin_scale=float(scale), label=label, confident=True)


class SceneSource:
    """Holds the latest context. A tagger thread calls ``set``; the planner reads ``get``."""

    def __init__(self, initial: Optional[SceneContext] = None):
        self._ctx = initial or SceneContext()

    def set(self, ctx: SceneContext) -> None:
        self._ctx = ctx

    def set_tags(self, tags, confident: bool = True) -> None:
        self._ctx = SceneContext.from_tags(tags, confident=confident)

    def get(self) -> SceneContext:
        return self._ctx
