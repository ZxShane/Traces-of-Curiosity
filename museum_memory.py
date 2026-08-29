#!/usr/bin/env python3
"""SQLite persistence for museum visits, events, progress and preferences."""

import json
import re
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def identifier(prefix: str) -> str:
    return "{}_{}".format(prefix, uuid.uuid4().hex)


class MuseumMemory:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(str(self.path), timeout=10.0)
        self.connection.row_factory = sqlite3.Row
        self._initialize()

    def close(self) -> None:
        self.connection.close()

    def __enter__(self) -> "MuseumMemory":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()

    def _initialize(self) -> None:
        self.connection.executescript(
            """
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS museum_visits (
                visit_id TEXT PRIMARY KEY,
                started_at TEXT NOT NULL,
                ended_at TEXT,
                status TEXT NOT NULL,
                current_zone_id TEXT,
                current_exhibit_id TEXT,
                metadata_json TEXT NOT NULL DEFAULT '{}'
            );
            CREATE TABLE IF NOT EXISTS museum_events (
                event_id TEXT PRIMARY KEY,
                visit_id TEXT NOT NULL,
                started_at TEXT NOT NULL,
                ended_at TEXT NOT NULL,
                caption TEXT NOT NULL,
                speech_transcript TEXT NOT NULL DEFAULT '',
                event_type TEXT NOT NULL,
                zone_id TEXT,
                exhibit_id TEXT,
                salience REAL NOT NULL DEFAULT 0.5,
                evidence_json TEXT NOT NULL DEFAULT '{}',
                preference_processed INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                FOREIGN KEY (visit_id) REFERENCES museum_visits(visit_id)
            );
            CREATE INDEX IF NOT EXISTS museum_events_visit_idx
                ON museum_events(visit_id, started_at);
            CREATE TABLE IF NOT EXISTS museum_progress (
                visit_id TEXT NOT NULL,
                exhibit_id TEXT NOT NULL,
                narration_step INTEGER NOT NULL DEFAULT 0,
                explained INTEGER NOT NULL DEFAULT 0,
                question_count INTEGER NOT NULL DEFAULT 0,
                dwell_seconds REAL NOT NULL DEFAULT 0,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (visit_id, exhibit_id)
            );
            CREATE TABLE IF NOT EXISTS child_preferences (
                preference_id TEXT PRIMARY KEY,
                statement TEXT NOT NULL,
                category TEXT NOT NULL DEFAULT 'preference',
                confidence REAL NOT NULL,
                support_count INTEGER NOT NULL DEFAULT 1,
                evidence_event_ids_json TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'active',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS interest_moments (
                moment_id TEXT PRIMARY KEY,
                visit_id TEXT NOT NULL,
                event_id TEXT NOT NULL,
                captured_at TEXT NOT NULL,
                exhibit_id TEXT NOT NULL,
                subject TEXT NOT NULL,
                edge_score REAL NOT NULL,
                reasons_json TEXT NOT NULL DEFAULT '[]',
                photo_path TEXT NOT NULL,
                target_track_id INTEGER,
                cloud_status TEXT NOT NULL,
                cloud_confidence REAL,
                cloud_subject TEXT NOT NULL DEFAULT '',
                cloud_reason TEXT NOT NULL DEFAULT '',
                cloud_caption TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY (visit_id) REFERENCES museum_visits(visit_id),
                FOREIGN KEY (event_id) REFERENCES museum_events(event_id)
            );
            CREATE INDEX IF NOT EXISTS interest_moments_visit_idx
                ON interest_moments(visit_id, captured_at);
            """
        )
        self.connection.commit()

    def start_visit(self, metadata: Optional[Dict[str, Any]] = None) -> str:
        active = self.connection.execute(
            "SELECT visit_id FROM museum_visits WHERE status='active' ORDER BY started_at DESC LIMIT 1"
        ).fetchone()
        if active:
            return str(active["visit_id"])
        visit_id = identifier("visit")
        self.connection.execute(
            "INSERT INTO museum_visits VALUES (?, ?, NULL, 'active', NULL, NULL, ?)",
            (visit_id, utc_now(), json.dumps(metadata or {}, ensure_ascii=False)),
        )
        self.connection.commit()
        return visit_id

    def active_visit_id(self) -> Optional[str]:
        row = self.connection.execute(
            "SELECT visit_id FROM museum_visits WHERE status='active' ORDER BY started_at DESC LIMIT 1"
        ).fetchone()
        return str(row["visit_id"]) if row else None

    def update_location(self, visit_id: str, zone_id: Optional[str], exhibit_id: Optional[str]) -> None:
        self.connection.execute(
            "UPDATE museum_visits SET current_zone_id=?, current_exhibit_id=? WHERE visit_id=?",
            (zone_id, exhibit_id, visit_id),
        )
        self.connection.commit()

    def finish_visit(self, visit_id: str) -> None:
        self.connection.execute(
            "UPDATE museum_visits SET status='completed', ended_at=? WHERE visit_id=?",
            (utc_now(), visit_id),
        )
        self.connection.commit()

    def add_event(
        self,
        visit_id: str,
        caption: str,
        event_type: str,
        started_at: Optional[str] = None,
        ended_at: Optional[str] = None,
        speech_transcript: str = "",
        zone_id: Optional[str] = None,
        exhibit_id: Optional[str] = None,
        salience: float = 0.5,
        evidence: Optional[Dict[str, Any]] = None,
    ) -> str:
        if not caption.strip():
            raise ValueError("事件 caption 不能为空")
        event_id = identifier("event")
        now = utc_now()
        self.connection.execute(
            """INSERT INTO museum_events (
                event_id, visit_id, started_at, ended_at, caption, speech_transcript,
                event_type, zone_id, exhibit_id, salience, evidence_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (event_id, visit_id, started_at or now, ended_at or now, caption.strip(),
             speech_transcript.strip(), event_type, zone_id, exhibit_id,
             max(0.0, min(1.0, float(salience))),
             json.dumps(evidence or {}, ensure_ascii=False), now),
        )
        self.connection.commit()
        return event_id

    def update_progress(
        self, visit_id: str, exhibit_id: str, narration_step: int,
        explained: bool, question_increment: int = 0, dwell_seconds: float = 0.0,
    ) -> None:
        self.connection.execute(
            """INSERT INTO museum_progress (
                visit_id, exhibit_id, narration_step, explained, question_count,
                dwell_seconds, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(visit_id, exhibit_id) DO UPDATE SET
                narration_step=excluded.narration_step,
                explained=excluded.explained,
                question_count=museum_progress.question_count + excluded.question_count,
                dwell_seconds=MAX(museum_progress.dwell_seconds, excluded.dwell_seconds),
                updated_at=excluded.updated_at""",
            (visit_id, exhibit_id, max(0, int(narration_step)), int(bool(explained)),
             max(0, int(question_increment)), max(0.0, float(dwell_seconds)), utc_now()),
        )
        self.connection.commit()

    def pending_preference_events(self, limit: int = 20) -> List[Dict[str, Any]]:
        rows = self.connection.execute(
            """SELECT * FROM museum_events WHERE preference_processed=0
               ORDER BY started_at ASC LIMIT ?""", (max(1, int(limit)),)
        ).fetchall()
        return [dict(row) for row in rows]

    def apply_preferences(self, event_ids: List[str], preferences: List[Dict[str, Any]]) -> None:
        allowed = set(event_ids)
        now = utc_now()
        with self.connection:
            for item in preferences:
                evidence = [value for value in item.get("evidence_event_ids", []) if value in allowed]
                statement = str(item.get("statement", "")).strip()
                if not statement or not evidence:
                    continue
                self.connection.execute(
                    """INSERT INTO child_preferences VALUES (?, ?, ?, ?, ?, ?, 'active', ?, ?)""",
                    (identifier("pref"), statement, str(item.get("category", "preference")),
                     max(0.0, min(1.0, float(item.get("confidence", 0.5)))), 1,
                     json.dumps(evidence, ensure_ascii=False), now, now),
                )
            if event_ids:
                marks = ",".join("?" for _ in event_ids)
                self.connection.execute(
                    "UPDATE museum_events SET preference_processed=1 WHERE event_id IN ({})".format(marks),
                    event_ids,
                )

    def add_interest_moment(
        self, visit_id: str, event_id: str, captured_at: str, exhibit_id: str,
        subject: str, edge_score: float, reasons: List[str], photo_path: str,
        target_track_id: Optional[int], cloud_status: str,
    ) -> str:
        moment_id = identifier("interest")
        now = utc_now()
        self.connection.execute(
            """INSERT INTO interest_moments (
                moment_id, visit_id, event_id, captured_at, exhibit_id, subject,
                edge_score, reasons_json, photo_path, target_track_id, cloud_status,
                created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (moment_id, visit_id, event_id, captured_at, exhibit_id, subject,
             max(0.0, min(1.0, float(edge_score))),
             json.dumps(reasons, ensure_ascii=False), photo_path, target_track_id,
             cloud_status, now, now),
        )
        self.connection.commit()
        return moment_id

    def update_interest_review(
        self, moment_id: str, status: str, confidence: float,
        subject: str, reason: str, caption: str,
    ) -> None:
        self.connection.execute(
            """UPDATE interest_moments SET cloud_status=?, cloud_confidence=?,
               cloud_subject=?, cloud_reason=?, cloud_caption=?, updated_at=?
               WHERE moment_id=?""",
            (status, max(0.0, min(1.0, float(confidence))), subject, reason,
             caption, utc_now(), moment_id),
        )
        self.connection.commit()

    def interest_moment(self, moment_id: str) -> Optional[Dict[str, Any]]:
        row = self.connection.execute(
            "SELECT * FROM interest_moments WHERE moment_id=?", (moment_id,)
        ).fetchone()
        return dict(row) if row else None

    def retrieve_interest_context(
        self, visit_id: str, exhibit_id: Optional[str], query: str = "", limit: int = 8,
    ) -> Dict[str, Any]:
        """Retrieve compact, evidence-bearing context for one cloud interest review."""
        rows = self.connection.execute(
            """SELECT event_id, started_at, caption, speech_transcript, event_type,
                      zone_id, exhibit_id, salience
               FROM museum_events WHERE visit_id=? ORDER BY started_at DESC LIMIT 30""",
            (visit_id,),
        ).fetchall()
        query_terms = set(re.findall(r"[\w\u4e00-\u9fff]", str(query).lower()))

        def relevance(row) -> tuple:
            text = "{} {}".format(row["caption"], row["speech_transcript"]).lower()
            overlap = sum(1 for term in query_terms if term in text)
            same_exhibit = int(bool(exhibit_id) and row["exhibit_id"] == exhibit_id)
            has_dialogue = int(bool(row["speech_transcript"]))
            return same_exhibit * 10 + overlap + has_dialogue, str(row["started_at"])

        ranked = sorted(rows, key=relevance, reverse=True)[:max(1, int(limit))]
        preference_rows = self.connection.execute(
            """SELECT statement, category, confidence, support_count, updated_at,
                      evidence_event_ids_json
               FROM child_preferences WHERE status='active'
               ORDER BY confidence DESC, updated_at DESC LIMIT 100"""
        ).fetchall()
        visit_event_ids = {
            str(row["event_id"]) for row in self.connection.execute(
                "SELECT event_id FROM museum_events WHERE visit_id=?", (visit_id,)
            ).fetchall()
        }
        preferences = []
        for row in preference_rows:
            try:
                evidence_ids = set(json.loads(row["evidence_event_ids_json"]))
            except (TypeError, ValueError, json.JSONDecodeError):
                evidence_ids = set()
            if evidence_ids & visit_event_ids:
                value = dict(row)
                value.pop("evidence_event_ids_json", None)
                preferences.append(value)
            if len(preferences) >= 8:
                break
        progress = []
        if exhibit_id:
            progress = self.connection.execute(
                """SELECT exhibit_id, narration_step, explained, question_count,
                          dwell_seconds, updated_at
                   FROM museum_progress WHERE visit_id=? AND exhibit_id=?""",
                (visit_id, exhibit_id),
            ).fetchall()
        return {
            "relevant_events": [dict(row) for row in ranked],
            "known_preferences": preferences,
            "current_exhibit_progress": [dict(row) for row in progress],
        }

    def retrieve_dialogue_context(
        self, visit_id: str, query: str, limit: int = 4,
    ) -> Dict[str, Any]:
        """Retrieve only memories semantically related to the current question.

        Unlike interest review, dialogue retrieval must not pad an empty result
        with merely recent events: doing so can make a small LLM answer the
        previous question again.
        """
        rows = self.connection.execute(
            """SELECT event_id, started_at, caption, speech_transcript, event_type,
                      zone_id, exhibit_id, salience
               FROM museum_events WHERE visit_id=? ORDER BY started_at DESC LIMIT 60""",
            (visit_id,),
        ).fetchall()

        stop_terms = {
            "一下", "什么", "怎么", "可以", "小派", "小潘", "请问", "现在",
            "这个", "那个", "我们", "你们", "我的", "你的", "了吗", "的是",
        }

        def terms(value: str) -> set:
            result = set(re.findall(r"[a-z0-9_]{2,}", str(value).lower()))
            for run in re.findall(r"[\u4e00-\u9fff]{2,}", str(value)):
                if len(run) <= 6:
                    result.add(run)
                for size in (2, 3):
                    result.update(run[index:index + size] for index in range(len(run) - size + 1))
            return {term for term in result if term not in stop_terms}

        query_terms = terms(query)
        ranked = []
        for recency, row in enumerate(rows):
            overlap = query_terms & terms("{} {}".format(row["caption"], row["speech_transcript"]))
            if not overlap:
                continue
            score = len(overlap) * 10.0 + float(row["salience"] or 0.0) - recency * 0.01
            ranked.append((score, dict(row)))
        ranked.sort(key=lambda item: item[0], reverse=True)

        event_ids = {
            str(row["event_id"]) for row in self.connection.execute(
                "SELECT event_id FROM museum_events WHERE visit_id=?", (visit_id,)
            ).fetchall()
        }
        preferences = []
        for row in self.connection.execute(
            """SELECT statement, category, confidence, support_count, updated_at,
                      evidence_event_ids_json
               FROM child_preferences WHERE status='active'
               ORDER BY confidence DESC, updated_at DESC LIMIT 100"""
        ).fetchall():
            try:
                evidence_ids = set(json.loads(row["evidence_event_ids_json"]))
            except (TypeError, ValueError, json.JSONDecodeError):
                evidence_ids = set()
            if evidence_ids & event_ids:
                value = dict(row)
                value.pop("evidence_event_ids_json", None)
                preferences.append(value)
            if len(preferences) >= 4:
                break

        visit = self.connection.execute(
            """SELECT current_zone_id, current_exhibit_id
               FROM museum_visits WHERE visit_id=?""", (visit_id,)
        ).fetchone()
        return {
            "relevant_events": [row for _, row in ranked[:max(1, int(limit))]],
            "known_preferences": preferences,
            "current_location": dict(visit) if visit else {},
        }

    def visit_summary(self, visit_id: str) -> Dict[str, Any]:
        visit = self.connection.execute(
            "SELECT * FROM museum_visits WHERE visit_id=?", (visit_id,)
        ).fetchone()
        events = self.connection.execute(
            "SELECT * FROM museum_events WHERE visit_id=? ORDER BY started_at", (visit_id,)
        ).fetchall()
        progress = self.connection.execute(
            "SELECT * FROM museum_progress WHERE visit_id=? ORDER BY updated_at", (visit_id,)
        ).fetchall()
        preference_rows = self.connection.execute(
            "SELECT * FROM child_preferences WHERE status='active' ORDER BY updated_at"
        ).fetchall()
        visit_event_ids = {str(row["event_id"]) for row in events}
        preferences = []
        for row in preference_rows:
            try:
                evidence_ids = set(json.loads(row["evidence_event_ids_json"]))
            except (TypeError, ValueError, json.JSONDecodeError):
                evidence_ids = set()
            if evidence_ids & visit_event_ids:
                preferences.append(dict(row))
        interest_moments = self.connection.execute(
            "SELECT * FROM interest_moments WHERE visit_id=? ORDER BY captured_at", (visit_id,)
        ).fetchall()
        return {
            "visit": dict(visit) if visit else None,
            "events": [dict(row) for row in events],
            "progress": [dict(row) for row in progress],
            "preferences": preferences,
            "interest_moments": [dict(row) for row in interest_moments],
        }
