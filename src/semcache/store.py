"""SQLite-backed persistent store (stdlib ``sqlite3`` only).

One table holds cached entries; a meta table holds lifetime counters
(backend calls, misses) so stats survive a restart. Entries carry a
TTL, a hit count and a last-hit timestamp for LRU/LFU eviction.
"""

from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

from .normalize import normalize
from .tokens import count_tokens

_SCHEMA = """
CREATE TABLE IF NOT EXISTS entries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    prompt TEXT NOT NULL,
    normalized TEXT NOT NULL UNIQUE,
    response TEXT NOT NULL,
    prompt_tokens INTEGER NOT NULL,
    response_tokens INTEGER NOT NULL,
    created_at REAL NOT NULL,
    last_hit_at REAL NOT NULL,
    hits INTEGER NOT NULL DEFAULT 0,
    ttl_seconds REAL
);
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_entries_last_hit ON entries(last_hit_at);
"""


@dataclass
class Entry:
    id: int
    prompt: str
    normalized: str
    response: str
    prompt_tokens: int
    response_tokens: int
    created_at: float
    last_hit_at: float
    hits: int
    ttl_seconds: float | None

    def expired(self, now: float | None = None) -> bool:
        if self.ttl_seconds is None:
            return False
        return (now if now is not None else time.time()) - self.created_at > self.ttl_seconds


class Store:
    """Thin SQLite wrapper; one connection, explicit commits."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.path))
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(_SCHEMA)
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    # -- counters -------------------------------------------------------
    def bump_counter(self, key: str, delta: int = 1) -> int:
        row = self.conn.execute(
            "SELECT value FROM meta WHERE key = ?", (key,)
        ).fetchone()
        value = (row["value"] if row else 0) + delta
        self.conn.execute(
            "INSERT INTO meta(key, value) VALUES(?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = ?",
            (key, value, value),
        )
        self.conn.commit()
        return value

    def get_counter(self, key: str) -> int:
        row = self.conn.execute(
            "SELECT value FROM meta WHERE key = ?", (key,)
        ).fetchone()
        return row["value"] if row else 0

    # -- entries --------------------------------------------------------
    def put(self, prompt: str, response: str, ttl_seconds: float | None = None,
            now: float | None = None) -> Entry:
        now = time.time() if now is None else now
        norm = normalize(prompt)
        self.conn.execute(
            "INSERT INTO entries(prompt, normalized, response, prompt_tokens,"
            " response_tokens, created_at, last_hit_at, hits, ttl_seconds)"
            " VALUES(?, ?, ?, ?, ?, ?, ?, 0, ?)"
            " ON CONFLICT(normalized) DO UPDATE SET"
            " prompt = excluded.prompt, response = excluded.response,"
            " prompt_tokens = excluded.prompt_tokens,"
            " response_tokens = excluded.response_tokens,"
            " created_at = excluded.created_at,"
            " last_hit_at = excluded.last_hit_at, ttl_seconds = excluded.ttl_seconds",
            (prompt, norm, response, count_tokens(prompt),
             count_tokens(response), now, now, ttl_seconds),
        )
        self.conn.commit()
        return self.get_by_normalized(norm)

    def get_by_normalized(self, normalized: str) -> Entry | None:
        row = self.conn.execute(
            "SELECT * FROM entries WHERE normalized = ?", (normalized,)
        ).fetchone()
        return self._row_to_entry(row) if row else None

    def all_entries(self) -> list[Entry]:
        rows = self.conn.execute("SELECT * FROM entries ORDER BY id").fetchall()
        return [self._row_to_entry(r) for r in rows]

    def record_hit(self, entry_id: int, now: float | None = None) -> None:
        now = time.time() if now is None else now
        self.conn.execute(
            "UPDATE entries SET hits = hits + 1, last_hit_at = ? WHERE id = ?",
            (now, entry_id),
        )
        self.conn.commit()

    def delete(self, entry_id: int) -> None:
        self.conn.execute("DELETE FROM entries WHERE id = ?", (entry_id,))
        self.conn.commit()

    def delete_expired(self, now: float | None = None) -> int:
        now = time.time() if now is None else now
        expired = [e for e in self.all_entries() if e.expired(now)]
        for entry in expired:
            self.delete(entry.id)
        return len(expired)

    def evict_lru(self, keep: int) -> list[int]:
        """Drop least-recently-hit entries until only *keep* remain."""
        entries = self.all_entries()
        if len(entries) <= keep:
            return []
        # Evict by last hit, then by fewest hits (LFU tie-break).
        ordered = sorted(entries, key=lambda e: (e.last_hit_at, e.hits))
        doomed = ordered[: len(entries) - keep]
        for entry in doomed:
            self.delete(entry.id)
        return [e.id for e in doomed]

    def count(self) -> int:
        row = self.conn.execute("SELECT COUNT(*) AS n FROM entries").fetchone()
        return row["n"]

    @staticmethod
    def _row_to_entry(row: sqlite3.Row) -> Entry:
        return Entry(
            id=row["id"], prompt=row["prompt"], normalized=row["normalized"],
            response=row["response"], prompt_tokens=row["prompt_tokens"],
            response_tokens=row["response_tokens"],
            created_at=row["created_at"], last_hit_at=row["last_hit_at"],
            hits=row["hits"], ttl_seconds=row["ttl_seconds"],
        )
