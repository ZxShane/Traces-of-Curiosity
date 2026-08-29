#!/usr/bin/env python3

import unittest

import numpy as np

from enrollment_lock import choose_enrollment_candidate, guidance_prompt_for_problem


def unit(values):
    value = np.asarray(values, dtype=np.float32)
    return value / np.linalg.norm(value)


class EnrollmentLockTests(unittest.TestCase):
    def test_distance_guidance_prompts_are_actionable(self):
        self.assertEqual(guidance_prompt_for_problem("distance_too_close"), "stand_farther")
        self.assertEqual(guidance_prompt_for_problem("person_clipped"), "stand_farther")
        self.assertEqual(guidance_prompt_for_problem("distance_too_far"), "stand_closer")
        self.assertEqual(guidance_prompt_for_problem("person_too_small"), "stand_closer")
        self.assertIsNone(guidance_prompt_for_problem("depth_missing"))

    def test_initial_owner_must_be_centered(self):
        passer = {"feature": unit([1, 0, 0]), "center_offset": 0.18}
        selected, reason, _ = choose_enrollment_candidate(
            [passer], [], 0.58, 0.04, 0.10
        )
        self.assertIsNone(selected)
        self.assertEqual(reason, "owner_not_centered")

    def test_initial_lock_chooses_nearest_center(self):
        owner = {"feature": unit([1, 0, 0]), "center_offset": 0.02}
        passer = {"feature": unit([0, 1, 0]), "center_offset": 0.08}
        selected, _, _ = choose_enrollment_candidate(
            [passer, owner], [], 0.58, 0.04, 0.10
        )
        self.assertIs(selected, owner)

    def test_locked_owner_wins_with_passer_present(self):
        owner_feature = unit([1.0, 0.1, 0.0])
        owner = {"feature": unit([0.98, 0.12, 0.0]), "center_offset": 0.06}
        passer = {"feature": unit([0.1, 0.99, 0.0]), "center_offset": 0.01}
        selected, reason, score = choose_enrollment_candidate(
            [passer, owner], [owner_feature], 0.58, 0.04, 0.10
        )
        self.assertIs(selected, owner)
        self.assertEqual(reason, "appearance_lock")
        self.assertGreater(score, 0.9)

    def test_unmatched_passer_does_not_replace_owner(self):
        passer = {"feature": unit([0, 1, 0]), "center_offset": 0.01}
        selected, reason, _ = choose_enrollment_candidate(
            [passer], [unit([1, 0, 0])], 0.58, 0.04, 0.10
        )
        self.assertIsNone(selected)
        self.assertEqual(reason, "owner_not_matched")

    def test_ambiguous_identity_pauses(self):
        first = {"feature": unit([1, 0.10, 0]), "center_offset": 0.02}
        second = {"feature": unit([1, 0.12, 0]), "center_offset": 0.03}
        selected, reason, _ = choose_enrollment_candidate(
            [first, second], [unit([1, 0, 0])], 0.58, 0.04, 0.10
        )
        self.assertIsNone(selected)
        self.assertEqual(reason, "identity_ambiguous")


if __name__ == "__main__":
    unittest.main()
