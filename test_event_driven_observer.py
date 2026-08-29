import unittest

from museum_assistant import ExhibitObservationPolicy


class ExhibitObservationPolicyTests(unittest.TestCase):
    def test_requires_stable_exhibit_and_stable_absence(self):
        policy = ExhibitObservationPolicy(confirm_frames=3, absent_frames=2)
        self.assertEqual(policy.update("tent"), (None, False, False))
        self.assertEqual(policy.update("tent"), (None, False, False))
        self.assertEqual(policy.update("tent"), ("tent", True, False))
        self.assertEqual(policy.update(None), ("tent", False, False))
        self.assertEqual(policy.update(None), (None, False, True))

    def test_no_duplicate_acquisition_for_same_exhibit(self):
        policy = ExhibitObservationPolicy(confirm_frames=1, absent_frames=1)
        self.assertEqual(policy.update("tent"), ("tent", True, False))
        self.assertEqual(policy.update("tent"), ("tent", False, False))


if __name__ == "__main__":
    unittest.main()
