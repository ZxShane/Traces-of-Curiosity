import sqlite3
import tempfile
import unittest
from pathlib import Path

from clear_session_memory import clear_session_memory
from museum_memory import MuseumMemory


class ClearSessionMemoryTest(unittest.TestCase):
    def test_clears_databases_and_session_artifacts_but_keeps_voice_preview(self):
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory)
            memory_dir = project / "memory"
            with MuseumMemory(memory_dir / "museum_memory.db") as memory:
                visit_id = memory.start_visit()
                memory.add_event(visit_id, "孩子正在观察故宫模型。", "dialogue")

            generic = sqlite3.connect(str(memory_dir / "memory.db"))
            generic.execute("CREATE TABLE episodes (episode_id TEXT)")
            generic.execute("INSERT INTO episodes VALUES ('one')")
            generic.commit()
            generic.close()

            (memory_dir / "interest_photos").mkdir()
            (memory_dir / "interest_photos" / "moment.jpg").write_bytes(b"jpeg")
            (memory_dir / "report.json").write_text("{}", encoding="utf-8")
            run_dir = project / "voice_vision_chat" / "run"
            run_dir.mkdir(parents=True)
            (run_dir / "user_utterance.wav").write_bytes(b"user")
            (run_dir / "reply.wav").write_bytes(b"reply")
            (run_dir / "aishell3_child_preview.wav").write_bytes(b"keep")

            result = clear_session_memory(project)

            with sqlite3.connect(str(memory_dir / "museum_memory.db")) as connection:
                self.assertEqual(connection.execute("SELECT COUNT(*) FROM museum_events").fetchone()[0], 0)
                self.assertEqual(connection.execute("SELECT COUNT(*) FROM museum_visits").fetchone()[0], 0)
            with sqlite3.connect(str(memory_dir / "memory.db")) as connection:
                self.assertEqual(connection.execute("SELECT COUNT(*) FROM episodes").fetchone()[0], 0)
            self.assertFalse((memory_dir / "interest_photos" / "moment.jpg").exists())
            self.assertFalse((memory_dir / "report.json").exists())
            self.assertFalse((run_dir / "user_utterance.wav").exists())
            self.assertFalse((run_dir / "reply.wav").exists())
            self.assertTrue((run_dir / "aishell3_child_preview.wav").exists())
            self.assertGreaterEqual(sum(sum(v.values()) for v in result["database_rows"].values()), 3)


if __name__ == "__main__":
    unittest.main()
