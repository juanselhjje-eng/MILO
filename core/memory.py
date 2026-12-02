"""Persistent SQLite memory for conversations, projects and preferences."""
from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class Memory:
    """Small SQLite memory store. Each operation uses its own connection."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        configured = db_path or os.getenv("MILO_DB_PATH", "data/milo.sqlite3")
        self.db_path = Path(configured).expanduser()
        if str(self.db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(str(self.db_path), timeout=10)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA journal_mode = WAL")
        return connection

    def _initialize(self) -> None:
        with self._connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    role TEXT NOT NULL CHECK(role IN ('user','assistant','system')),
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_messages_created ON messages(id);
                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    category TEXT NOT NULL CHECK(category IN ('project','preference','fact')),
                    key TEXT NOT NULL,
                    value TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    UNIQUE(category, key)
                );
            """)

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat()

    def add_message(self, role: str, content: str) -> int:
        if role not in {"user", "assistant", "system"}:
            raise ValueError("role must be user, assistant or system")
        if not content.strip():
            raise ValueError("content cannot be empty")
        with self._connect() as db:
            cursor = db.execute(
                "INSERT INTO messages(role, content, created_at) VALUES (?, ?, ?)",
                (role, content.strip(), self._now()),
            )
            return int(cursor.lastrowid)

    def get_history(self, limit: int = 20) -> list[dict[str, str]]:
        if limit < 1:
            raise ValueError("limit must be positive")
        with self._connect() as db:
            rows = db.execute(
                "SELECT role, content FROM messages ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [{"role": row["role"], "content": row["content"]} for row in reversed(rows)]

    def remember(self, category: str, key: str, value: Any) -> None:
        if category not in {"project", "preference", "fact"}:
            raise ValueError("category must be project, preference or fact")
        if not key.strip():
            raise ValueError("key cannot be empty")
        serialized = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
        with self._connect() as db:
            db.execute("""
                INSERT INTO memories(category, key, value, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(category, key) DO UPDATE SET
                    value=excluded.value, updated_at=excluded.updated_at
            """, (category, key.strip(), serialized, self._now()))

    def recall(self, category: str | None = None) -> list[dict[str, str]]:
        with self._connect() as db:
            if category:
                rows = db.execute(
                    "SELECT category, key, value FROM memories WHERE category=? ORDER BY key",
                    (category,),
                ).fetchall()
            else:
                rows = db.execute(
                    "SELECT category, key, value FROM memories ORDER BY category, key"
                ).fetchall()
        return [dict(row) for row in rows]

    def forget(self, category: str, key: str) -> bool:
        with self._connect() as db:
            cursor = db.execute(
                "DELETE FROM memories WHERE category=? AND key=?", (category, key)
            )
            return cursor.rowcount > 0

    def clear_history(self) -> int:
        with self._connect() as db:
            cursor = db.execute("DELETE FROM messages")
            return cursor.rowcount
