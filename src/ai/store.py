"""Isolated per-user SQLite persistence and secret sanitization for HOSE AI Assistant."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sqlite3
from typing import Any, Iterator
import uuid

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_AI_DB = PROJECT_ROOT / "data" / "ai_assistant.db"

_SECRET_RE = re.compile(
    r"(sk-[A-Za-z0-9_\-]{12,}|gsk_[A-Za-z0-9_\-]{12,}|AIza[A-Za-z0-9_\-]{12,}|AQ\.[A-Za-z0-9._\-]{12,}|Bearer\s+[A-Za-z0-9._\-]{12,})",
    re.IGNORECASE,
)


class AIIsolationError(PermissionError):
    """Raised when attempting to access or delete another user's AI conversation."""


def redact_sensitive_text(text: str) -> str:
    """Scrub accidental API keys or bearer tokens before saving chat logs."""
    return _SECRET_RE.sub("***REDACTED***", str(text or ""))


class AIConversationStore:
    """Thread-safe SQLite store keeping AI chat history strictly isolated by user_id."""

    def __init__(self, db_path: str | Path = DEFAULT_AI_DB):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self, *, immediate: bool = False) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0, isolation_level=None if immediate else "")
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        if immediate:
            conn.execute("BEGIN IMMEDIATE")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS ai_conversations (
                    conv_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    language TEXT NOT NULL DEFAULT 'vi',
                    created_at_utc TEXT NOT NULL,
                    updated_at_utc TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS ai_messages (
                    msg_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conv_id TEXT NOT NULL REFERENCES ai_conversations(conv_id) ON DELETE CASCADE,
                    user_id TEXT NOT NULL,
                    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
                    content TEXT NOT NULL,
                    chart_spec_json TEXT,
                    metadata_json TEXT,
                    created_at_utc TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_ai_conv_user
                    ON ai_conversations (user_id, updated_at_utc DESC);
                CREATE INDEX IF NOT EXISTS idx_ai_msg_conv
                    ON ai_messages (conv_id, msg_id ASC);
                """
            )

    def create_conversation(
        self,
        user_id: str,
        *,
        title: str = "New Chat",
        language: str = "vi",
    ) -> str:
        uid = str(user_id).strip()
        if not uid:
            raise ValueError("user_id cannot be empty.")
        cid = uuid.uuid4().hex[:12]
        now_iso = datetime.now(timezone.utc).isoformat()
        clean_title = redact_sensitive_text(title).strip()[:80] or "Cuộc trò chuyện mới"
        with self._connect(immediate=True) as conn:
            conn.execute(
                """
                INSERT INTO ai_conversations (conv_id, user_id, title, language, created_at_utc, updated_at_utc)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (cid, uid, clean_title, "en" if str(language).lower() == "en" else "vi", now_iso, now_iso),
            )
        return cid

    def list_conversations(self, user_id: str, *, limit: int = 30) -> list[dict[str, Any]]:
        uid = str(user_id).strip()
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT conv_id, user_id, title, language, created_at_utc, updated_at_utc
                FROM ai_conversations
                WHERE user_id = ?
                ORDER BY updated_at_utc DESC
                LIMIT ?
                """,
                (uid, int(limit)),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_messages(self, conv_id: str, *, user_id: str, limit: int = 100) -> list[dict[str, Any]]:
        uid = str(user_id).strip()
        with self._connect() as conn:
            owner = conn.execute(
                "SELECT user_id FROM ai_conversations WHERE conv_id = ?",
                (str(conv_id),),
            ).fetchone()
            if owner is None:
                return []
            if str(owner["user_id"]) != uid:
                raise AIIsolationError("Không có quyền truy cập hội thoại của tài khoản khác.")
            rows = conn.execute(
                """
                SELECT msg_id, conv_id, user_id, role, content, chart_spec_json, metadata_json, created_at_utc
                FROM ai_messages
                WHERE conv_id = ? AND user_id = ?
                ORDER BY msg_id ASC
                LIMIT ?
                """,
                (str(conv_id), uid, int(limit)),
            ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            item["chart_spec"] = json.loads(item["chart_spec_json"]) if item.get("chart_spec_json") else None
            item["metadata"] = json.loads(item["metadata_json"]) if item.get("metadata_json") else {}
            out.append(item)
        return out

    def append_message(
        self,
        conv_id: str,
        *,
        user_id: str,
        role: str,
        content: str,
        chart_spec: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        update_title_if_first: bool = True,
    ) -> int:
        uid = str(user_id).strip()
        if role not in ("user", "assistant"):
            raise ValueError(f"Unsupported chat role: {role}")
        now_iso = datetime.now(timezone.utc).isoformat()
        clean_content = redact_sensitive_text(content)
        chart_json = json.dumps(chart_spec, ensure_ascii=False) if chart_spec else None
        meta_json = json.dumps(metadata, ensure_ascii=False, default=str) if metadata else None

        with self._connect(immediate=True) as conn:
            conv = conn.execute(
                "SELECT user_id, title FROM ai_conversations WHERE conv_id = ?",
                (str(conv_id),),
            ).fetchone()
            if conv is None:
                raise ValueError(f"Conversation '{conv_id}' not found.")
            if str(conv["user_id"]) != uid:
                raise AIIsolationError("Không được phép ghi vào hội thoại của tài khoản khác.")

            cur = conn.execute(
                """
                INSERT INTO ai_messages (conv_id, user_id, role, content, chart_spec_json, metadata_json, created_at_utc)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (str(conv_id), uid, role, clean_content, chart_json, meta_json, now_iso),
            )
            msg_id = int(cur.lastrowid)
            if update_title_if_first and role == "user":
                cnt = conn.execute(
                    "SELECT COUNT(*) FROM ai_messages WHERE conv_id = ? AND role = 'user'",
                    (str(conv_id),),
                ).fetchone()[0]
                if int(cnt) == 1:
                    short_title = clean_content.strip().splitlines()[0][:52]
                    conn.execute(
                        "UPDATE ai_conversations SET title = ?, updated_at_utc = ? WHERE conv_id = ?",
                        (short_title or conv["title"], now_iso, str(conv_id)),
                    )
                    return msg_id
            conn.execute(
                "UPDATE ai_conversations SET updated_at_utc = ? WHERE conv_id = ?",
                (now_iso, str(conv_id)),
            )
        return msg_id

    def delete_conversation(self, conv_id: str, *, user_id: str) -> bool:
        uid = str(user_id).strip()
        with self._connect(immediate=True) as conn:
            owner = conn.execute(
                "SELECT user_id FROM ai_conversations WHERE conv_id = ?",
                (str(conv_id),),
            ).fetchone()
            if owner is None:
                return False
            if str(owner["user_id"]) != uid:
                raise AIIsolationError("Không được phép xóa hội thoại của tài khoản khác.")
            conn.execute("DELETE FROM ai_conversations WHERE conv_id = ? AND user_id = ?", (str(conv_id), uid))
        return True

    def clear_user_history(self, user_id: str) -> int:
        uid = str(user_id).strip()
        with self._connect(immediate=True) as conn:
            cur = conn.execute("DELETE FROM ai_conversations WHERE user_id = ?", (uid,))
            return int(cur.rowcount)
