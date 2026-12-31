"""
Privacy-First SQLite Session Storage for GAZE 3D / Human Intelligence Platform.

Enforces explicit user consent before saving any session data, and provides
full session listing, inspection, and permanent deletion.
"""

from __future__ import annotations

from contextlib import closing
import json
import os
import sqlite3
import time
from typing import Any, Dict, List, Optional

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DB_PATH = os.path.join(BASE_DIR, "data", "sessions.db")


class SessionStore:
    """SQLite-backed session history with explicit consent enforcement."""

    def __init__(self, db_path: str = DEFAULT_DB_PATH):
        self.db_path = db_path
        os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with closing(self._connect()) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    source TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    duration_sec REAL NOT NULL DEFAULT 0,
                    consent_given INTEGER NOT NULL,
                    summary_json TEXT NOT NULL,
                    transcript_json TEXT NOT NULL,
                    findings_json TEXT NOT NULL,
                    events_json TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def save_session(
        self,
        session_id: str,
        title: str,
        source: str,
        duration_sec: float,
        consent_given: bool,
        summary: Dict[str, Any],
        transcript: List[Dict[str, Any]],
        findings: List[Dict[str, Any]],
        events: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        if not consent_given:
            raise ValueError("Explicit user consent is required before saving a session.")

        created_at = time.time()
        with closing(self._connect()) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO sessions (
                    session_id, title, source, created_at, duration_sec, consent_given,
                    summary_json, transcript_json, findings_json, events_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    title.strip() or "Untitled Session",
                    source.strip() or "webcam",
                    created_at,
                    float(max(0.0, duration_sec)),
                    1,
                    json.dumps(summary),
                    json.dumps(transcript),
                    json.dumps(findings),
                    json.dumps(events[:5000]),
                ),
            )
            conn.commit()

        return {
            "session_id": session_id,
            "title": title.strip() or "Untitled Session",
            "source": source,
            "created_at": created_at,
            "duration_sec": round(float(max(0.0, duration_sec)), 2),
            "transcript_turns": len(transcript),
            "findings_count": len(findings),
            "events_count": min(len(events), 5000),
        }

    def list_sessions(self, limit: int = 50) -> List[Dict[str, Any]]:
        with closing(self._connect()) as conn:
            rows = conn.execute(
                """
                SELECT session_id, title, source, created_at, duration_sec,
                       summary_json, transcript_json, findings_json
                FROM sessions
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (max(1, min(200, limit)),),
            ).fetchall()

        out: List[Dict[str, Any]] = []
        for r in rows:
            summary = json.loads(r["summary_json"] or "{}")
            transcript = json.loads(r["transcript_json"] or "[]")
            findings = json.loads(r["findings_json"] or "[]")
            out.append(
                {
                    "session_id": r["session_id"],
                    "title": r["title"],
                    "source": r["source"],
                    "created_at": r["created_at"],
                    "duration_sec": round(float(r["duration_sec"]), 2),
                    "transcript_turns": len(transcript),
                    "findings_count": len(findings),
                    "summary": summary,
                }
            )
        return out

    def get_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        with closing(self._connect()) as conn:
            r = conn.execute(
                "SELECT * FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
        if not r:
            return None
        return {
            "session_id": r["session_id"],
            "title": r["title"],
            "source": r["source"],
            "created_at": r["created_at"],
            "duration_sec": round(float(r["duration_sec"]), 2),
            "consent_given": bool(r["consent_given"]),
            "summary": json.loads(r["summary_json"] or "{}"),
            "transcript": json.loads(r["transcript_json"] or "[]"),
            "findings": json.loads(r["findings_json"] or "[]"),
            "events": json.loads(r["events_json"] or "[]"),
        }

    def delete_session(self, session_id: str) -> bool:
        with closing(self._connect()) as conn:
            cur = conn.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))
            conn.commit()
            return cur.rowcount > 0
