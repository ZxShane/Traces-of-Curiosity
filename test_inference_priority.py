import tempfile
import unittest
from pathlib import Path

from inference_lock import InferenceLease, InteractivePriority


class InferencePriorityTests(unittest.TestCase):
    def test_background_yields_during_interactive_conversation(self):
        with tempfile.TemporaryDirectory() as directory:
            lock = str(Path(directory) / "qwen.lock")
            marker = str(Path(directory) / "interactive")
            intent = InteractivePriority(marker)
            intent.activate()
            lease = InferenceLease(lock, blocking=False, interactive_path=marker)
            self.assertFalse(lease.acquire())
            intent.deactivate()
            self.assertTrue(lease.acquire())
            lease.release()


if __name__ == "__main__":
    unittest.main()
