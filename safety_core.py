#!/usr/bin/env python3
"""Pure safety helpers shared by the follower and museum assistant."""

from dataclasses import dataclass
from typing import Iterable, Optional


@dataclass(frozen=True)
class PersonPosition:
    track_id: int
    distance_m: float
    lateral_m: float
    confidence: float = 1.0
    is_target: bool = False


@dataclass(frozen=True)
class FrontPersonDecision:
    blocked: bool
    nearest: Optional[PersonPosition]
    reason: str


def detect_front_person(
    people: Iterable[PersonPosition],
    stop_distance_m: float,
    corridor_half_width_m: float,
    min_confidence: float = 0.35,
) -> FrontPersonDecision:
    """Return a conservative stop decision for people inside the forward corridor."""
    candidates = [
        person
        for person in people
        if person.confidence >= min_confidence
        and 0.0 < person.distance_m <= stop_distance_m
        and abs(person.lateral_m) <= corridor_half_width_m
    ]
    if not candidates:
        return FrontPersonDecision(False, None, "front_corridor_clear")
    nearest = min(candidates, key=lambda item: item.distance_m)
    return FrontPersonDecision(True, nearest, "front_person_too_close")


class SafetyLatch:
    """Release a safety stop only after several consecutive clear frames."""

    def __init__(self, clear_frames: int = 5):
        self.clear_frames = max(1, int(clear_frames))
        self.blocked = False
        self._clear_count = 0

    def update(self, blocked_now: bool) -> bool:
        if blocked_now:
            self.blocked = True
            self._clear_count = 0
        elif self.blocked:
            self._clear_count += 1
            if self._clear_count >= self.clear_frames:
                self.blocked = False
                self._clear_count = 0
        return self.blocked
