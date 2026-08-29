#!/usr/bin/env python3
"""Erase session memories after the unified Xiaopai runtime has stopped."""

import argparse
import sqlite3
from pathlib import Path
from typing import Dict


MEMORY_ARTIFACT_SUFFIXES = {".json", ".jpg", ".jpeg", ".png", ".wav"}
RUNTIME_DIALOGUE_FILES = ("user_utterance.wav", "reply.wav")


def clear_database(path: Path) -> Dict[str, int]:
    if not path.exists():
        return {}
    connection = sqlite3.connect(str(path), timeout=10.0)
    try:
        connection.execute("PRAGMA foreign_keys=OFF")
        tables = [
            str(row[0]) for row in connection.execute(
                """SELECT name FROM sqlite_master
                   WHERE type='table' AND name NOT LIKE 'sqlite_%'"""
            )
        ]
        removed: Dict[str, int] = {}
        for table in tables:
            safe = table.replace('"', '""')
            removed[table] = int(connection.execute(
                'SELECT COUNT(*) FROM "{}"'.format(safe)
            ).fetchone()[0])
            connection.execute('DELETE FROM "{}"'.format(safe))
        if connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='sqlite_sequence'"
        ).fetchone():
            connection.execute("DELETE FROM sqlite_sequence")
        connection.commit()
        connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        connection.execute("VACUUM")
        return removed
    finally:
        connection.close()


def clear_session_memory(project_dir: Path) -> Dict[str, object]:
    project_dir = Path(project_dir).expanduser().resolve()
    memory_dir = project_dir / "memory"
    database_rows: Dict[str, Dict[str, int]] = {}
    if memory_dir.exists():
        for database in sorted(memory_dir.glob("*.db")):
            database_rows[database.name] = clear_database(database)

    deleted_files = []
    if memory_dir.exists():
        for path in sorted(memory_dir.rglob("*")):
            if path.is_file() and path.suffix.lower() in MEMORY_ARTIFACT_SUFFIXES:
                path.unlink()
                deleted_files.append(str(path.relative_to(project_dir)))

    voice_run = project_dir / "voice_vision_chat" / "run"
    for name in RUNTIME_DIALOGUE_FILES:
        path = voice_run / name
        if path.exists():
            path.unlink()
            deleted_files.append(str(path.relative_to(project_dir)))

    return {"database_rows": database_rows, "deleted_files": deleted_files}


def main() -> int:
    parser = argparse.ArgumentParser(description="清空本轮小派记忆与对话缓存")
    parser.add_argument("--project-dir", default="~/Desktop/zhaoxian")
    args = parser.parse_args()
    result = clear_session_memory(Path(args.project_dir))
    row_count = sum(sum(tables.values()) for tables in result["database_rows"].values())
    print("本轮记忆已清空：数据库记录%d条，记忆/对话文件%d个。" % (
        row_count, len(result["deleted_files"])
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
