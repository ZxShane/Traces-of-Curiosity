#!/usr/bin/env python3
"""Deterministic roadshow callout scheduling, independent of ROS."""

import random
from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence


@dataclass(frozen=True)
class RoadshowCallout:
    kind: str
    text: str
    priority: int


class RoadshowCalloutPolicy:
    def __init__(self, settings: Dict[str, Any], rng: Optional[random.Random] = None):
        self.enabled = bool(settings.get("enabled", False))
        self.interval_min = max(1.0, float(settings.get("interval_min_seconds", 10.0)))
        self.interval_max = max(
            self.interval_min, float(settings.get("interval_max_seconds", 15.0))
        )
        self.gaze_cooldown = max(1.0, float(settings.get("gaze_cooldown_seconds", 30.0)))
        self.roam_phrases = self._phrases(settings.get("roam_phrases", []))
        self.gaze_phrases = self._phrases(settings.get("gaze_phrases", []))
        self.rng = rng or random.Random()
        self.was_roaming = False
        self.person_facing = False
        self.last_update_at: Optional[float] = None
        self.walk_seconds = 0.0
        self.walk_target_seconds = self._new_walk_target()
        self.next_gaze_allowed_at = 0.0
        self.last_roam_text = ""
        self.last_gaze_text = ""

    @staticmethod
    def _phrases(values: Sequence[Any]):
        return tuple(str(value).strip() for value in values if str(value).strip())

    def _new_walk_target(self) -> float:
        return self.rng.uniform(self.interval_min, self.interval_max)

    def _restart_walk_counter(self) -> None:
        self.walk_seconds = 0.0
        self.walk_target_seconds = self._new_walk_target()

    def _choose(self, phrases, previous: str) -> str:
        candidates = [value for value in phrases if value != previous] or list(phrases)
        return self.rng.choice(candidates) if candidates else ""

    def update(
        self, now: float, roaming: bool, person_facing_camera: bool,
    ) -> Optional[RoadshowCallout]:
        if not self.enabled:
            return None

        delta = 0.0 if self.last_update_at is None else max(0.0, now - self.last_update_at)
        self.last_update_at = now
        if roaming:
            # The observer runs several times per second. Count only intervals
            # in which the chassis is actively commanded to move; stopping
            # pauses this counter instead of resetting it.
            self.walk_seconds += min(delta, 1.0)

        newly_facing = (
            bool(roaming) and bool(person_facing_camera)
            and (not self.person_facing or not self.was_roaming)
        )
        self.person_facing = bool(person_facing_camera)
        if newly_facing and now >= self.next_gaze_allowed_at and self.gaze_phrases:
            text = self._choose(self.gaze_phrases, self.last_gaze_text)
            self.last_gaze_text = text
            self.next_gaze_allowed_at = now + self.gaze_cooldown
            self._restart_walk_counter()
            self.was_roaming = bool(roaming)
            return RoadshowCallout("roadshow_gaze", text, 20)

        if not roaming:
            self.was_roaming = False
            return None
        self.was_roaming = True
        if self.walk_seconds < self.walk_target_seconds or not self.roam_phrases:
            return None
        text = self._choose(self.roam_phrases, self.last_roam_text)
        self.last_roam_text = text
        self.walk_seconds = max(0.0, self.walk_seconds - self.walk_target_seconds)
        self.walk_target_seconds = self._new_walk_target()
        return RoadshowCallout("roadshow_roam", text, 60)
