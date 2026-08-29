#!/usr/bin/env python3
"""Pure helpers for selecting the enrolled person while ignoring passersby."""

from typing import Dict, List, Optional, Tuple

import numpy as np


def guidance_prompt_for_problem(reason: str) -> Optional[str]:
    """Map enrollment failures to an actionable voice prompt."""
    base_reason = str(reason or "").split(":", 1)[0]
    if base_reason in ("distance_too_close", "person_clipped"):
        return "stand_farther"
    if base_reason in ("distance_too_far", "person_too_small"):
        return "stand_closer"
    return None


def _profile_similarity(feature: np.ndarray, embeddings: np.ndarray, centroid: np.ndarray) -> float:
    """Match the follower's centroid/best-view score without camera dependencies."""
    centroid_score = float(np.dot(feature, centroid))
    prototype_scores = embeddings @ feature
    best_views = np.sort(prototype_scores)[-min(3, len(prototype_scores)):]
    return 0.55 * centroid_score + 0.45 * float(best_views.mean())


def choose_enrollment_candidate(
    candidates: List[Dict],
    identity_features: List[np.ndarray],
    min_similarity: float,
    min_margin: float,
    initial_center_tolerance: float,
) -> Tuple[Optional[Dict], str, Optional[float]]:
    """Choose the owner candidate, or pause when identity is not unambiguous.

    Before the first sample, only a person very near the image centre can take
    ownership. Afterwards appearance similarity, rather than detection count,
    controls the selection so unrelated people may remain in the frame.
    """
    if not candidates:
        return None, "no_valid_candidate", None

    if not identity_features:
        ordered = sorted(candidates, key=lambda item: item["center_offset"])
        if ordered[0]["center_offset"] > initial_center_tolerance:
            return None, "owner_not_centered", None
        return ordered[0], "initial_center_lock", None

    embeddings = np.stack(identity_features).astype(np.float32)
    centroid = embeddings.mean(axis=0)
    centroid /= max(float(np.linalg.norm(centroid)), 1e-8)
    scored = []
    for candidate in candidates:
        score = _profile_similarity(candidate["feature"], embeddings, centroid)
        scored.append((score, candidate))
    scored.sort(key=lambda item: item[0], reverse=True)
    best_score, best = scored[0]
    if best_score < min_similarity:
        return None, "owner_not_matched", best_score
    if len(scored) > 1 and best_score - scored[1][0] < min_margin:
        return None, "identity_ambiguous", best_score
    return best, "appearance_lock", best_score
