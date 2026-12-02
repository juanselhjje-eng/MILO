"""Persistent SQLite memory for conversations, projects and preferences."""
from __future__ import annotations

import json
import os
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class Memory:
    """Lightweight SQLite store with explicit connection cleanup."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        configured = str(
            db_path if db_path is not None
            else (os.getenv("MILO_DB_PATH") or "data/milo.sqlite3")
        )
        self.db_path = Path(configured).expanduser()
        self._use_uri = configured == ":memory:"
        self._keeper: sqlite3.Connection | None = None

        if self._use_uri:
            # A named shared in-memory database survives between per-operation
            # connections while the keeper connection remains open.
            self._database = f"file:milo_{uuid.uuid4().hex}?mode=memory&cache=shared"
            self._keeper = sqlite3.connect(self._database, uri=True, timeout=10)
        else:
            path = self.db_path
            if not path.is_absolute():
                path = PROJECT_ROOT / path
            path.parent.mkdir(parents=True, exist_ok=True)
            self.db_path = path
            self._database = str(path)

        self._initialize()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(
            self._database, timeout=10, uri=self._use_uri
        )
        connection.row_factory = sqlite3.Row
        try:
            connection.execute("PRAGMA foreign_keys = ON")
            if not self._use_uri:
                connection.execute("PRAGMA journal_mode = WAL")
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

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
        if not isinstance(content, str) or not content.strip():
            raise ValueError("content cannot be empty")
        with self._connect() as db:
            cursor = db.execute(
                "INSERT INTO messages(role, content, created_at) VALUES (?, ?, ?)",
                (role, content.strip(), self._now()),
            )
            return int(cursor.lastrowid)

    def get_history(self, limit: int = 20) -> list[dict[str, str]]:
        if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
            raise ValueError("limit must be a positive integer")
        with self._connect() as db:
            rows = db.execute(
                "SELECT role, content FROM messages ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [{"role": row["role"], "content": row["content"]} for row in reversed(rows)]

    def remember(self, category: str, key: str, value: Any) -> None:
        if category not in {"project", "preference", "fact"}:
            raise ValueError("category must be project, preference or fact")
        if not isinstance(key, str) or not key.strip():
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
        if category is not None and category not in {"project", "preference", "fact"}:
            raise ValueError("Unknown memory category")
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
        if category not in {"project", "preference", "fact"}:
            raise ValueError("Unknown memory category")
        with self._connect() as db:
            cursor = db.execute(
                "DELETE FROM memories WHERE category=? AND key=?", (category, key)
            )
            return cursor.rowcount > 0

    def clear_history(self) -> int:
        with self._connect() as db:
            cursor = db.execute("DELETE FROM messages")
            return cursor.rowcount

    def close(self) -> None:
        """Close the keeper connection used by shared in-memory databases."""
        if self._keeper is not None:
            self._keeper.close()
            self._keeper = None
