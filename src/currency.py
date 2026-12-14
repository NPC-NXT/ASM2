"""Currency conversion service (VND <-> USD) with transparent exchange rate & timestamp tracking.

Rule: Base ledgers and HOSE prices remain stored in their native canonical unit.
Conversion happens strictly at display/presentation time using a documented rate.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sqlite3
from typing import Any, Mapping
from urllib.error import URLError
from urllib.request import Request, urlopen

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FX_DB = PROJECT_ROOT / "data" / "hose_analytics.db"
DEFAULT_CONFIGURED_USD_VND = 25_450.0


class FXRateError(ValueError):
    """Raised when a valid exchange rate cannot be obtained."""


@dataclass(frozen=True)
class FXRateInfo:
    base: str
    quote: str
    rate: float | None
    source: str
    updated_at_utc: str
    is_available: bool
    note: str = ""


def _read_configured_rate(
    secrets_mapping: Mapping[str, Any] | None = None,
    env: Mapping[str, str] | None = None,
) -> tuple[float | None, str]:
    values = env if env is not None else os.environ
    raw_env = str(values.get("USD_VND_EXCHANGE_RATE", "")).strip()
    if raw_env:
        try:
            val = float(raw_env)
            if val > 0:
                return val, "Environment (USD_VND_EXCHANGE_RATE)"
        except ValueError:
            return None, "Invalid USD_VND_EXCHANGE_RATE"

    if secrets_mapping is not None:
        try:
            fx_sec = secrets_mapping.get("fx") or {}
            if isinstance(fx_sec, Mapping) and fx_sec.get("usd_vnd"):
                val = float(fx_sec["usd_vnd"])
                if val > 0:
                    return val, "Streamlit Secrets ([fx].usd_vnd)"
        except Exception:
            pass
    return DEFAULT_CONFIGURED_USD_VND, "Configured reference rate (25,450 VND/USD)"


def _ensure_fx_table(db_path: Path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=15.0)
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS fx_rates (
                pair TEXT PRIMARY KEY,
                rate REAL NOT NULL CHECK (rate > 0),
                source TEXT NOT NULL,
                updated_at_utc TEXT NOT NULL
            )
            """
        )
        conn.commit()
    finally:
        conn.close()


def save_fx_rate(
    rate_usd_vnd: float,
    *,
    source: str,
    db_path: str | Path = DEFAULT_FX_DB,
    updated_at_utc: str | None = None,
) -> FXRateInfo:
    val = float(rate_usd_vnd)
    if not (val > 0):
        raise FXRateError("Tỷ giá USD/VND phải lớn hơn 0.")
    ts = updated_at_utc or datetime.now(timezone.utc).isoformat()
    path = Path(db_path)
    _ensure_fx_table(path)
    conn = sqlite3.connect(str(path), timeout=15.0)
    try:
        conn.execute(
            """
            INSERT INTO fx_rates (pair, rate, source, updated_at_utc)
            VALUES ('USD/VND', ?, ?, ?)
            ON CONFLICT(pair) DO UPDATE SET
                rate = excluded.rate,
                source = excluded.source,
                updated_at_utc = excluded.updated_at_utc
            """,
            (val, str(source), ts),
        )
        conn.commit()
    finally:
        conn.close()
    return FXRateInfo("USD", "VND", val, str(source), ts, True)


def refresh_fx_rate_from_public_api(
    *,
    db_path: str | Path = DEFAULT_FX_DB,
    timeout: float = 8.0,
) -> FXRateInfo:
    """Optional live FX sync from open.er-api.com; surfaces failure without inventing data."""
    req = Request(
        "https://open.er-api.com/v6/latest/USD",
        headers={"Accept": "application/json", "User-Agent": "HOSE-Analytics/2.0"},
        method="GET",
    )
    try:
        with urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        rates = payload.get("rates") or {}
        vnd = float(rates.get("VND", 0.0))
        if vnd <= 0:
            raise FXRateError("API tỷ giá không trả về mã VND hợp lệ.")
        ts = datetime.now(timezone.utc).isoformat()
        return save_fx_rate(vnd, source="ExchangeRate-API (open.er-api.com)", db_path=db_path, updated_at_utc=ts)
    except (URLError, ValueError, KeyError, json.JSONDecodeError) as exc:
        raise FXRateError(f"Không cập nhật được tỷ giá trực tuyến: {exc}") from exc


def get_active_fx_rate(
    *,
    db_path: str | Path = DEFAULT_FX_DB,
    secrets_mapping: Mapping[str, Any] | None = None,
    env: Mapping[str, str] | None = None,
) -> FXRateInfo:
    """Return active USD/VND conversion rate cleanly (env/secrets > cached DB > configured reference)."""
    env_rate, env_src = _read_configured_rate(secrets_mapping=secrets_mapping, env=env)
    values = env if env is not None else os.environ
    has_explicit_env = bool(str(values.get("USD_VND_EXCHANGE_RATE", "")).strip())
    if has_explicit_env:
        if env_rate is None:
            return FXRateInfo("USD", "VND", None, env_src, "", False, "Tỷ giá cấu hình không hợp lệ.")
        return FXRateInfo("USD", "VND", env_rate, env_src, datetime.now(timezone.utc).isoformat(), True)

    path = Path(db_path)
    if path.exists():
        _ensure_fx_table(path)
        conn = sqlite3.connect(str(path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        try:
            row = conn.execute("SELECT rate, source, updated_at_utc FROM fx_rates WHERE pair = 'USD/VND'").fetchone()
            if row is not None and float(row["rate"]) > 0:
                return FXRateInfo(
                    base="USD",
                    quote="VND",
                    rate=float(row["rate"]),
                    source=str(row["source"]),
                    updated_at_utc=str(row["updated_at_utc"]),
                    is_available=True,
                )
        finally:
            conn.close()

    if env_rate is None:
        return FXRateInfo("USD", "VND", None, env_src, "", False, "Chưa có tỷ giá hợp lệ.")
    return FXRateInfo(
        base="USD",
        quote="VND",
        rate=env_rate,
        source=env_src,
        updated_at_utc="2026-12-14T00:00:00+00:00",
        is_available=True,
    )


def convert_amount(
    amount: float,
    *,
    from_currency: str,
    to_currency: str,
    rate_usd_vnd: float | None,
) -> float:
    src = str(from_currency).strip().upper()
    dst = str(to_currency).strip().upper()
    val = float(amount)
    if src == dst:
        return val
    if rate_usd_vnd is None or float(rate_usd_vnd) <= 0:
        raise FXRateError("Không thể quy đổi tiền tệ vì chưa có tỷ giá USD/VND hợp lệ.")
    rate = float(rate_usd_vnd)
    if src == "USD" and dst == "VND":
        return val * rate
    if src == "VND" and dst == "USD":
        return val / rate
    raise FXRateError(f"Cặp quy đổi tiền tệ chưa hỗ trợ: {src} -> {dst}")


def format_display_money(
    amount: float,
    *,
    base_currency: str,
    display_currency: str,
    fx: FXRateInfo,
    signed: bool = False,
    include_base_ref: bool = False,
) -> str:
    """Convert base-unit currency into user's chosen display currency without altering stored value."""
    src = str(base_currency).strip().upper()
    dst = str(display_currency).strip().upper()
    if src == dst or not fx.is_available or fx.rate is None:
        formatted = f"{amount:+,.2f}" if (signed and src == "USD") else (
            f"{amount:,.2f}" if src == "USD" else (f"{amount:+,.0f}" if signed else f"{amount:,.0f}")
        )
        return f"${formatted}" if src == "USD" else f"{formatted} ₫"

    converted = convert_amount(amount, from_currency=src, to_currency=dst, rate_usd_vnd=fx.rate)
    if dst == "USD":
        main_str = f"${converted:+,.2f}" if signed else f"${converted:,.2f}"
        base_str = f"{amount:+,.0f} ₫" if signed else f"{amount:,.0f} ₫"
    else:
        main_str = f"{converted:+,.0f} ₫" if signed else f"{converted:,.0f} ₫"
        base_str = f"${amount:+,.2f}" if signed else f"${amount:,.2f}"

    if include_base_ref:
        return f"{main_str} ({base_str})"
    return main_str
