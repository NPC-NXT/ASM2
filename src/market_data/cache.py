"""Isolated SQLite Trading Market Data cache (never touches Research Data)."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import sqlite3
from typing import Any, Iterable, Iterator, Mapping

import pandas as pd

from src.data.universe import RESEARCH_TICKERS

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MARKET_CACHE_DB = PROJECT_ROOT / "data" / "trading_market.db"


def redact_secrets(text: str, secret_values: Iterable[str] = ()) -> str:
    """Scrub API keys/secrets/tokens before saving logs or connection errors."""
    clean = str(text or "")
    for secret in secret_values:
        s = str(secret or "").strip()
        if s and len(s) >= 4:
            clean = clean.replace(s, "***REDACTED***")
    return clean


class MarketDataCache:
    """Thread-safe SQLite store exclusively for Trading Market Data (quotes, intraday bars, audit)."""

    def __init__(self, db_path: str | Path = DEFAULT_MARKET_CACHE_DB):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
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
                CREATE TABLE IF NOT EXISTS market_quotes (
                    ticker TEXT NOT NULL,
                    market_mode TEXT NOT NULL CHECK (market_mode IN ('REAL_MARKET_DATA', 'SIMULATED_MARKET')),
                    open_price REAL,
                    high_price REAL,
                    low_price REAL,
                    close_price REAL,
                    last_price REAL,
                    ref_price REAL,
                    ceiling_price REAL,
                    floor_price REAL,
                    change_pct REAL,
                    volume REAL NOT NULL DEFAULT 0,
                    updated_at_utc TEXT NOT NULL,
                    data_status TEXT NOT NULL,
                    data_stream TEXT NOT NULL DEFAULT 'TRADING_MARKET_DATA',
                    source TEXT NOT NULL,
                    is_supported INTEGER NOT NULL DEFAULT 1,
                    anomaly_flags TEXT NOT NULL DEFAULT '',
                    PRIMARY KEY (ticker, market_mode)
                );

                CREATE TABLE IF NOT EXISTS market_bars (
                    ticker TEXT NOT NULL,
                    market_mode TEXT NOT NULL CHECK (market_mode IN ('REAL_MARKET_DATA', 'SIMULATED_MARKET')),
                    bar_time_utc TEXT NOT NULL,
                    open_price REAL NOT NULL,
                    high_price REAL NOT NULL,
                    low_price REAL NOT NULL,
                    close_price REAL NOT NULL,
                    volume REAL NOT NULL DEFAULT 0,
                    data_status TEXT NOT NULL,
                    source TEXT NOT NULL,
                    PRIMARY KEY (ticker, market_mode, bar_time_utc)
                );

                CREATE TABLE IF NOT EXISTS market_sync_logs (
                    log_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at_utc TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    transport TEXT NOT NULL,
                    market_mode TEXT NOT NULL,
                    status TEXT NOT NULL,
                    message TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_market_bars_lookup
                    ON market_bars (ticker, market_mode, bar_time_utc DESC);
                """
            )

    def upsert_quotes(self, quotes: Iterable[Mapping[str, Any]]) -> int:
        rows = []
        for q in quotes:
            rows.append(
                (
                    str(q["ticker"]).strip().upper(),
                    str(q.get("market_mode", "REAL_MARKET_DATA")),
                    q.get("open_price"),
                    q.get("high_price"),
                    q.get("low_price"),
                    q.get("close_price"),
                    q.get("last_price"),
                    q.get("ref_price"),
                    q.get("ceiling_price"),
                    q.get("floor_price"),
                    q.get("change_pct"),
                    float(q.get("volume") or 0.0),
                    str(q.get("updated_at_utc") or datetime.now(timezone.utc).isoformat()),
                    str(q.get("data_status") or "HISTORICAL"),
                    "TRADING_MARKET_DATA",
                    str(q.get("source") or "Cache"),
                    1 if q.get("is_supported", True) else 0,
                    str(q.get("anomaly_flags") or ""),
                )
            )
        if not rows:
            return 0
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO market_quotes (
                    ticker, market_mode, open_price, high_price, low_price, close_price, last_price,
                    ref_price, ceiling_price, floor_price, change_pct, volume, updated_at_utc,
                    data_status, data_stream, source, is_supported, anomaly_flags
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(ticker, market_mode) DO UPDATE SET
                    open_price = excluded.open_price,
                    high_price = excluded.high_price,
                    low_price = excluded.low_price,
                    close_price = excluded.close_price,
                    last_price = excluded.last_price,
                    ref_price = excluded.ref_price,
                    ceiling_price = excluded.ceiling_price,
                    floor_price = excluded.floor_price,
                    change_pct = excluded.change_pct,
                    volume = excluded.volume,
                    updated_at_utc = excluded.updated_at_utc,
                    data_status = excluded.data_status,
                    data_stream = excluded.data_stream,
                    source = excluded.source,
                    is_supported = excluded.is_supported,
                    anomaly_flags = excluded.anomaly_flags
                """,
                rows,
            )
        return len(rows)

    def get_quote(self, ticker: str, market_mode: str = "REAL_MARKET_DATA") -> dict[str, Any] | None:
        sym = str(ticker).strip().upper()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM market_quotes WHERE ticker = ? AND market_mode = ?",
                (sym, market_mode),
            ).fetchone()
        if row is None:
            return None
        d = dict(row)
        d["is_supported"] = bool(d["is_supported"])
        return d

    def list_quotes(
        self,
        *,
        market_mode: str = "REAL_MARKET_DATA",
        ensure_universe: Iterable[str] = RESEARCH_TICKERS,
    ) -> pd.DataFrame:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM market_quotes WHERE market_mode = ? ORDER BY ticker ASC",
                (market_mode,),
            ).fetchall()
        by_ticker = {str(r["ticker"]): {**dict(r), "is_supported": bool(r["is_supported"])} for r in rows}
        ordered = []
        now_iso = datetime.now(timezone.utc).isoformat()
        for t in ensure_universe:
            sym = str(t).strip().upper()
            if sym in by_ticker:
                ordered.append(by_ticker[sym])
            else:
                ordered.append(
                    {
                        "ticker": sym,
                        "market_mode": market_mode,
                        "open_price": None,
                        "high_price": None,
                        "low_price": None,
                        "close_price": None,
                        "last_price": None,
                        "ref_price": None,
                        "ceiling_price": None,
                        "floor_price": None,
                        "change_pct": None,
                        "volume": 0.0,
                        "updated_at_utc": now_iso,
                        "data_status": "UNAVAILABLE",
                        "data_stream": "TRADING_MARKET_DATA",
                        "source": "Chưa có dữ liệu",
                        "is_supported": False,
                        "anomaly_flags": "NO_QUOTE",
                    }
                )
        for sym, item in sorted(by_ticker.items()):
            if sym not in set(ensure_universe):
                ordered.append(item)
        return pd.DataFrame(ordered)

    def append_bars(
        self,
        bars: pd.DataFrame,
        *,
        market_mode: str = "REAL_MARKET_DATA",
    ) -> int:
        if bars is None or bars.empty:
            return 0
        rows = []
        for r in bars.itertuples(index=False):
            ts = pd.Timestamp(getattr(r, "Date"))
            if pd.isna(ts):
                continue
            bar_iso = ts.tz_localize("UTC").isoformat() if ts.tzinfo is None else ts.tz_convert("UTC").isoformat()
            rows.append(
                (
                    str(getattr(r, "Ticker")).strip().upper(),
                    market_mode,
                    bar_iso,
                    float(getattr(r, "Open")),
                    float(getattr(r, "High")),
                    float(getattr(r, "Low")),
                    float(getattr(r, "Close")),
                    float(getattr(r, "Volume")),
                    str(getattr(r, "DataStatus", "HISTORICAL")),
                    str(getattr(r, "Source", "Cache")),
                )
            )
        if not rows:
            return 0
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO market_bars (
                    ticker, market_mode, bar_time_utc, open_price, high_price,
                    low_price, close_price, volume, data_status, source
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(ticker, market_mode, bar_time_utc) DO UPDATE SET
                    open_price = excluded.open_price,
                    high_price = excluded.high_price,
                    low_price = excluded.low_price,
                    close_price = excluded.close_price,
                    volume = excluded.volume,
                    data_status = excluded.data_status,
                    source = excluded.source
                """,
                rows,
            )
        return len(rows)

    def replace_bars_for_ticker(
        self,
        ticker: str,
        bars: pd.DataFrame,
        *,
        market_mode: str = "REAL_MARKET_DATA",
    ) -> int:
        """Replace cached OHLCV bars for one ticker & mode (e.g. when switching 1m/5m/1D timeframe)."""
        sym = str(ticker).strip().upper()
        if bars is None or bars.empty:
            return 0
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM market_bars WHERE ticker = ? AND market_mode = ?",
                (sym, market_mode),
            )
        return self.append_bars(bars, market_mode=market_mode)

    def get_bars(
        self,
        ticker: str,
        *,
        market_mode: str = "REAL_MARKET_DATA",
        limit: int = 240,
    ) -> pd.DataFrame:
        sym = str(ticker).strip().upper()
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT bar_time_utc AS Date, ticker AS Ticker,
                       open_price AS Open, high_price AS High,
                       low_price AS Low, close_price AS Close,
                       volume AS Volume, data_status AS DataStatus, source AS Source
                FROM market_bars
                WHERE ticker = ? AND market_mode = ?
                ORDER BY bar_time_utc DESC
                LIMIT ?
                """,
                (sym, market_mode, int(limit)),
            ).fetchall()
        if not rows:
            return pd.DataFrame(columns=["Date", "Ticker", "Open", "High", "Low", "Close", "Volume", "DataStatus", "Source"])
        df = pd.DataFrame([dict(r) for r in reversed(rows)])
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce", utc=True)
        return df

    def log_sync(
        self,
        *,
        provider: str,
        transport: str,
        market_mode: str,
        status: str,
        message: str,
        secrets_to_mask: Iterable[str] = (),
    ) -> None:
        safe_msg = redact_secrets(message, secrets_to_mask)
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO market_sync_logs (created_at_utc, provider, transport, market_mode, status, message)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (now, str(provider), str(transport), str(market_mode), str(status), safe_msg),
            )

    def list_logs(self, limit: int = 50) -> pd.DataFrame:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT log_id, created_at_utc, provider, transport, market_mode, status, message FROM market_sync_logs ORDER BY log_id DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
        if not rows:
            return pd.DataFrame(columns=["log_id", "created_at_utc", "provider", "transport", "market_mode", "status", "message"])
        return pd.DataFrame([dict(r) for r in rows])
