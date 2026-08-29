import tempfile
import unittest
from pathlib import Path

import numpy as np

from exhibit_recognition import FeatureIndex, normalize


class ExhibitRecognitionTest(unittest.TestCase):
    def setUp(self):
        self.index = FeatureIndex(
            ["dino", "gear", "rocket"],
            ["恐龙", "齿轮", "火箭"],
            ["zone_a", "zone_a", "zone_b"],
            np.asarray([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype="float32"),
        )

    def test_top_match_with_zone_filter(self):
        result = self.index.match([np.asarray([0.95, 0.05, 0])], "zone_a", 3, 0.7, 0.1)
        self.assertTrue(result.accepted)
        self.assertEqual(result.best.exhibit_id, "dino")
        self.assertNotIn("rocket", [item.exhibit_id for item in result.candidates])

    def test_ambiguous_match_is_rejected(self):
        result = self.index.match([np.asarray([1, 1, 0])], "zone_a", 2, 0.5, 0.1)
        self.assertFalse(result.accepted)
        self.assertEqual(result.reason, "match_ambiguous")

    def test_index_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "index.npz"
            self.index.save(path)
            loaded = FeatureIndex.load(path)
            np.testing.assert_allclose(loaded.embeddings[0], normalize(np.asarray([1, 0, 0])))


if __name__ == "__main__":
    unittest.main()
