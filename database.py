"""database.py

Tiny SQLite layer for persisting one row per completed exercise session and
reading back a readable progress history. Schema is kept compatible with the
earlier prototype so existing ``sessions.db`` files keep working.

Only raw, measured counts are stored (good reps, total reps, timestamp). We do
not store or infer anything the camera cannot measure.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import datetime
from typing import List

DEFAULT_DB_PATH = "sessions.db"


@dataclass
class SessionRow:
    date: str
    exercise: str
    good_reps: int
    total_reps: int

    @property
    def percent(self) -> int:
        return int(100 * self.good_reps / self.total_reps) if self.total_reps else 0


class Database:
    """Thin wrapper over an SQLite ``sessions`` table."""

    def __init__(self, path: str = DEFAULT_DB_PATH):
        # check_same_thread=False so the (single) main loop can use it freely;
        # all writes here happen on the main thread regardless.
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self._ensure_schema()

    def _ensure_schema(self) -> None:
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                date        TEXT,
                exercise    TEXT,
                total_reps  INTEGER,
                good_reps   INTEGER
            )
            """
        )
        self.conn.commit()

    def save_session(self, exercise: str, total_reps: int, good_reps: int) -> None:
        """Persist one completed session (no-op if there were no reps)."""
        if total_reps <= 0:
            return
        self.conn.execute(
            "INSERT INTO sessions (date, exercise, total_reps, good_reps) VALUES (?, ?, ?, ?)",
            (datetime.now().strftime("%Y-%m-%d %H:%M"), exercise, total_reps, good_reps),
        )
        self.conn.commit()

    def history(self) -> List[SessionRow]:
        """Return all stored sessions, oldest first."""
        rows = self.conn.execute(
            "SELECT date, exercise, good_reps, total_reps FROM sessions ORDER BY id"
        ).fetchall()
        return [SessionRow(date=r[0], exercise=r[1], good_reps=r[2], total_reps=r[3]) for r in rows]

    def format_history(self) -> str:
        """Return a human-readable, aligned history table as a string."""
        rows = self.history()
        if not rows:
            return "\n=== Progress History ===\n(no sessions recorded yet)\n========================\n"

        lines = ["", "=== Progress History ==="]
        width = max(len(r.exercise) for r in rows)
        for r in rows:
            lines.append(
                f"{r.date} | {r.exercise.ljust(width)} | "
                f"{r.good_reps}/{r.total_reps} good ({r.percent}%)"
            )
        lines.append("========================")
        lines.append("")
        return "\n".join(lines)

    def close(self) -> None:
        self.conn.close()
