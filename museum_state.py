#!/usr/bin/env python3
"""Deterministic visit state and proactive-dialogue policy."""

import time
from dataclasses import dataclass
from typing import Any, Dict, Optional


@dataclass
class ProactiveAction:
    kind: str
    text: str
    priority: int
    zone_id: Optional[str] = None
    exhibit_id: Optional[str] = None


class TourStateMachine:
    def __init__(self, policy: Dict[str, Any], catalog: Dict[str, Any]):
        self.policy = policy
        self.catalog = catalog
        self.zone_id: Optional[str] = None
        self.exhibit_id: Optional[str] = None
        self.exhibit_since = 0.0
        self.last_proactive_at = 0.0
        self.last_question_at = 0.0
        self.explained = set()
        self.questions_asked = set()

    def apply_zone_hint(self, zone_id: str) -> None:
        if zone_id:
            self.zone_id = zone_id

    def _exhibit(self, exhibit_id: Optional[str]) -> Dict[str, Any]:
        if not exhibit_id:
            return {}
        return dict(self.catalog.get("exhibits", {}).get(exhibit_id, {}))

    def update(self, event: Dict[str, Any], now: Optional[float] = None) -> Optional[ProactiveAction]:
        now = time.monotonic() if now is None else float(now)
        observed_zone = str(event.get("zone_id") or "").strip() or None
        observed_exhibit = str(event.get("exhibit_id") or "").strip() or None
        if observed_zone:
            self.zone_id = observed_zone
        changed = observed_exhibit and observed_exhibit != self.exhibit_id
        if changed:
            self.exhibit_id = observed_exhibit
            self.exhibit_since = now

        cooldown = float(self.policy.get("proactive_cooldown_seconds", 60.0))
        if now - self.last_proactive_at < cooldown:
            return None
        child_present = bool(event.get("child_present", False))
        facing = bool(event.get("child_facing_exhibit", False))
        if not child_present or not self.exhibit_id:
            return None

        exhibit = self._exhibit(self.exhibit_id)
        if changed and self.exhibit_id not in self.explained:
            text = str(exhibit.get("intro") or event.get("suggested_narration") or "").strip()
            if text:
                self.explained.add(self.exhibit_id)
                self.last_proactive_at = now
                return ProactiveAction("explain", text, 30, self.zone_id, self.exhibit_id)

        dwell = max(0.0, now - self.exhibit_since)
        dwell_threshold = float(self.policy.get("interest_dwell_seconds", 10.0))
        if facing and dwell >= dwell_threshold and self.exhibit_id not in self.questions_asked:
            text = str(exhibit.get("question") or event.get("suggested_question") or "").strip()
            if text:
                self.questions_asked.add(self.exhibit_id)
                self.last_question_at = now
                self.last_proactive_at = now
                return ProactiveAction("ask", text, 40, self.zone_id, self.exhibit_id)
        return None

    def narration_step(self, exhibit_id: str) -> int:
        return 1 if exhibit_id in self.explained else 0

    def dwell_seconds(self, now: Optional[float] = None) -> float:
        if not self.exhibit_id or not self.exhibit_since:
            return 0.0
        current = time.monotonic() if now is None else float(now)
        return max(0.0, current - self.exhibit_since)
