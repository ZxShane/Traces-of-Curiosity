import unittest

from safety_core import PersonPosition, SafetyLatch, detect_front_person


class SafetyCoreTest(unittest.TestCase):
    def test_person_inside_corridor_blocks(self):
        result = detect_front_person(
            [PersonPosition(7, 0.8, 0.1, 0.9)], 1.0, 0.45
        )
        self.assertTrue(result.blocked)
        self.assertEqual(result.nearest.track_id, 7)

    def test_person_outside_corridor_does_not_block(self):
        result = detect_front_person(
            [PersonPosition(7, 0.7, 0.8, 0.9)], 1.0, 0.45
        )
        self.assertFalse(result.blocked)

    def test_latch_requires_clear_frames(self):
        latch = SafetyLatch(clear_frames=3)
        self.assertTrue(latch.update(True))
        self.assertTrue(latch.update(False))
        self.assertTrue(latch.update(False))
        self.assertFalse(latch.update(False))


if __name__ == "__main__":
    unittest.main()
