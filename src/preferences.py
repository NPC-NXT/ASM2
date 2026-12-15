"""Per-user regional, language, currency, timezone, and date-format preferences."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from typing import Any, Iterator, Mapping
from zoneinfo import ZoneInfo

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PREFS_DB = PROJECT_ROOT / "data" / "hose_analytics.db"
SETTINGS_JSON_PATH = PROJECT_ROOT / "data" / "user_settings.json"

SUPPORTED_LANGUAGES = ("vi", "en")
SUPPORTED_COUNTRIES = ("VN", "US", "SG", "OTHER")
SUPPORTED_CURRENCIES = ("VND", "USD")
SUPPORTED_DATE_FORMATS = ("DD/MM/YYYY", "MM/DD/YYYY", "YYYY-MM-DD")
SUPPORTED_TIMEZONES = ("Asia/Ho_Chi_Minh", "America/New_York", "Asia/Singapore", "UTC")
SUPPORTED_THEMES = ("light", "dark")

DEFAULT_PREFERENCES: dict[str, str] = {
    "language": "vi",
    "country": "VN",
    "currency": "VND",
    "date_format": "DD/MM/YYYY",
    "timezone": "Asia/Ho_Chi_Minh",
    "theme": "light",
}


def sanitize_preferences(raw: Mapping[str, Any] | None) -> dict[str, str]:
    merged = dict(DEFAULT_PREFERENCES)
    if raw:
        lang = str(raw.get("language") or "").strip().lower()
        if lang in SUPPORTED_LANGUAGES:
            merged["language"] = lang
        country = str(raw.get("country") or "").strip().upper()
        if country in SUPPORTED_COUNTRIES:
            merged["country"] = country
        currency = str(raw.get("currency") or "").strip().upper()
        if currency in SUPPORTED_CURRENCIES:
            merged["currency"] = currency
        dfmt = str(raw.get("date_format") or "").strip()
        if dfmt in SUPPORTED_DATE_FORMATS:
            merged["date_format"] = dfmt
        tz = str(raw.get("timezone") or "").strip()
        if tz in SUPPORTED_TIMEZONES:
            merged["timezone"] = tz
        theme = str(raw.get("theme") or "").strip().lower()
        if theme in SUPPORTED_THEMES:
            merged["theme"] = theme
    return merged


class PreferencesService:
    """Persist per-user UI preferences in SQLite (preserving UTC data timestamps)."""

    def __init__(
        self,
        db_path: str | Path = DEFAULT_PREFS_DB,
        json_fallback: str | Path = SETTINGS_JSON_PATH,
    ):
        self.db_path = Path(db_path)
        self.json_fallback = Path(json_fallback)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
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
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS user_preferences (
                    user_key TEXT PRIMARY KEY,
                    language TEXT NOT NULL DEFAULT 'vi',
                    country TEXT NOT NULL DEFAULT 'VN',
                    currency TEXT NOT NULL DEFAULT 'VND',
                    date_format TEXT NOT NULL DEFAULT 'DD/MM/YYYY',
                    timezone TEXT NOT NULL DEFAULT 'Asia/Ho_Chi_Minh',
                    theme TEXT NOT NULL DEFAULT 'light',
                    updated_at_utc TEXT NOT NULL
                )
                """
            )
            cols = {
                str(r["name"])
                for r in conn.execute("PRAGMA table_info(user_preferences)").fetchall()
            }
            if "theme" not in cols:
                conn.execute(
                    "ALTER TABLE user_preferences ADD COLUMN theme TEXT NOT NULL DEFAULT 'light'"
                )

    @staticmethod
    def user_key(auth_user: Mapping[str, Any] | None) -> str:
        if auth_user and auth_user.get("user_id") is not None:
            return f"auth_{auth_user['user_id']}"
        return "guest_local"

    def load(self, user_key: str = "guest_local") -> dict[str, str]:
        key = str(user_key or "guest_local").strip()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT language, country, currency, date_format, timezone, theme FROM user_preferences WHERE user_key = ?",
                (key,),
            ).fetchone()
        if row is not None:
            return sanitize_preferences(dict(row))

        if key == "guest_local" and self.json_fallback.exists():
            try:
                saved = json.loads(self.json_fallback.read_text(encoding="utf-8"))
                return sanitize_preferences(saved)
            except (OSError, ValueError, TypeError):
                pass
        return dict(DEFAULT_PREFERENCES)

    def save(self, prefs: Mapping[str, Any], user_key: str = "guest_local") -> dict[str, str]:
        clean = sanitize_preferences(prefs)
        key = str(user_key or "guest_local").strip()
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO user_preferences (user_key, language, country, currency, date_format, timezone, theme, updated_at_utc)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(user_key) DO UPDATE SET
                    language = excluded.language,
                    country = excluded.country,
                    currency = excluded.currency,
                    date_format = excluded.date_format,
                    timezone = excluded.timezone,
                    theme = excluded.theme,
                    updated_at_utc = excluded.updated_at_utc
                """,
                (
                    key,
                    clean["language"],
                    clean["country"],
                    clean["currency"],
                    clean["date_format"],
                    clean["timezone"],
                    clean["theme"],
                    now_iso,
                ),
            )
        if key == "guest_local":
            self.json_fallback.parent.mkdir(parents=True, exist_ok=True)
            self.json_fallback.write_text(json.dumps(clean, ensure_ascii=False, indent=2), encoding="utf-8")
        return clean


def format_timestamp_display(
    ts_utc: Any,
    *,
    tz_name: str = "Asia/Ho_Chi_Minh",
    date_format: str = "DD/MM/YYYY",
    with_time: bool = True,
) -> str:
    """Format a UTC timestamp in user's chosen timezone & date format without mutating stored data."""
    if ts_utc is None or str(ts_utc).strip() == "":
        return "—"
    try:
        parsed = pd.Timestamp(ts_utc)
        if pd.isna(parsed):
            return "—"
        if parsed.tzinfo is None:
            parsed = parsed.tz_localize("UTC")
        tz = ZoneInfo(tz_name if tz_name in SUPPORTED_TIMEZONES else "Asia/Ho_Chi_Minh")
        local_dt = parsed.to_pydatetime().astimezone(tz)
    except Exception:
        return str(ts_utc)

    fmt_map = {
        "DD/MM/YYYY": "%d/%m/%Y",
        "MM/DD/YYYY": "%m/%d/%Y",
        "YYYY-MM-DD": "%Y-%m-%d",
    }
    d_fmt = fmt_map.get(date_format, "%d/%m/%Y")
    return local_dt.strftime(f"{d_fmt} %H:%M" if with_time else d_fmt)
