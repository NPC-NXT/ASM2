"""Market data normalization, anomaly audit, and strict Research vs Trading Market separation."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd

from src.data.universe import RESEARCH_TICKERS
from src.features.market_board import hose_price_bounds_vnd

VALID_DATA_STATUSES = ("REAL_TIME", "DELAYED", "HISTORICAL", "UNAVAILABLE")
VALID_MARKET_MODES = ("REAL_MARKET_DATA", "SIMULATED_MARKET")
VALID_DATA_STREAMS = ("TRADING_MARKET_DATA", "RESEARCH_DATA")

QUOTE_COLUMNS = [
    "ticker",
    "open_price",
    "high_price",
    "low_price",
    "close_price",
    "last_price",
    "ref_price",
    "ceiling_price",
    "floor_price",
    "change_pct",
    "volume",
    "updated_at_utc",
    "data_status",
    "market_mode",
    "data_stream",
    "source",
    "is_supported",
    "anomaly_flags",
]

OHLCV_COLUMNS = [
    "Date",
    "Ticker",
    "Open",
    "High",
    "Low",
    "Close",
    "Volume",
    "UpdatedAtUTC",
    "DataStatus",
    "MarketMode",
    "DataStream",
    "Source",
]


def _to_float(val: Any, default: float | None = None) -> float | None:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return default
    try:
        parsed = float(val)
        return parsed if np.isfinite(parsed) else default
    except (TypeError, ValueError):
        return default


def _to_utc_iso(ts: Any) -> str:
    if ts is None or str(ts).strip() == "":
        return datetime.now(timezone.utc).isoformat()
    try:
        parsed = pd.Timestamp(ts)
        if pd.isna(parsed):
            return datetime.now(timezone.utc).isoformat()
        if parsed.tzinfo is None:
            parsed = parsed.tz_localize("UTC")
        else:
            parsed = parsed.tz_convert("UTC")
        return parsed.isoformat()
    except Exception:
        return datetime.now(timezone.utc).isoformat()


def normalize_data_status(
    claimed_status: str | None,
    *,
    is_live_verified: bool,
    is_simulated: bool = False,
) -> str:
    """Honest status classifier: never claims REAL_TIME for delayed, unverified, or simulated feeds."""
    if is_simulated:
        return "HISTORICAL"
    clean = str(claimed_status or "HISTORICAL").strip().upper()
    if clean == "UNAVAILABLE":
        return "UNAVAILABLE"
    if clean == "REAL_TIME":
        return "REAL_TIME" if is_live_verified else "DELAYED"
    if clean in VALID_DATA_STATUSES:
        return clean
    return "HISTORICAL"


class MarketDataNormalizer:
    """Normalizes REST/Streaming market payloads while preserving all 43 HOSE tickers cleanly."""

    def __init__(self, universe_tickers: Iterable[str] = RESEARCH_TICKERS):
        self.universe_tickers = tuple(str(t).strip().upper() for t in universe_tickers)

    def normalize_ohlcv(
        self,
        frame: pd.DataFrame,
        *,
        source: str,
        data_status: str = "HISTORICAL",
        is_live_verified: bool = False,
        market_mode: str = "REAL_MARKET_DATA",
        price_multiplier: float = 1.0,
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        """Normalize incoming OHLCV records without mutating input or Research Data."""
        if market_mode not in VALID_MARKET_MODES:
            raise ValueError(f"market_mode không hợp lệ: {market_mode}")

        honest_status = normalize_data_status(
            data_status,
            is_live_verified=is_live_verified,
            is_simulated=(market_mode == "SIMULATED_MARKET"),
        )
        if frame is None or frame.empty:
            empty = pd.DataFrame(columns=OHLCV_COLUMNS)
            return empty, {
                "input_rows": 0,
                "valid_rows": 0,
                "dropped_invalid_rows": 0,
                "duplicate_rows_removed": 0,
                "anomaly_rows": 0,
                "missing_universe_tickers": list(self.universe_tickers),
                "data_status": honest_status,
                "market_mode": market_mode,
            }

        df = frame.copy()
        rename_map = {}
        for col in df.columns:
            low = str(col).strip().lower()
            if low in {"date", "tradingdate", "timestamp", "time"}:
                rename_map[col] = "Date"
            elif low in {"ticker", "symbol", "code"}:
                rename_map[col] = "Ticker"
            elif low in {"open", "openprice"}:
                rename_map[col] = "Open"
            elif low in {"high", "highprice"}:
                rename_map[col] = "High"
            elif low in {"low", "lowprice"}:
                rename_map[col] = "Low"
            elif low in {"close", "closeprice", "last", "lastprice"}:
                rename_map[col] = "Close"
            elif low in {"volume", "totalvol", "klgd"}:
                rename_map[col] = "Volume"
        df = df.rename(columns=rename_map)

        required = {"Date", "Ticker", "Open", "High", "Low", "Close", "Volume"}
        missing_cols = required - set(df.columns)
        if missing_cols:
            raise ValueError(f"Dữ liệu API thiếu cột bắt buộc: {', '.join(sorted(missing_cols))}")

        input_rows = len(df)
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
        df["Ticker"] = df["Ticker"].astype("string").str.strip().str.upper()
        for c in ("Open", "High", "Low", "Close", "Volume"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
        if price_multiplier != 1.0:
            for c in ("Open", "High", "Low", "Close"):
                df[c] = df[c] * float(price_multiplier)

        valid_mask = (
            df["Date"].notna()
            & df["Ticker"].notna()
            & df["Ticker"].ne("")
            & df["Open"].gt(0)
            & df["High"].gt(0)
            & df["Low"].gt(0)
            & df["Close"].gt(0)
            & df["Volume"].ge(0)
        )
        anomaly_mask = valid_mask & (
            (df["High"] < df["Low"])
            | (df["High"] < df[["Open", "Close"]].max(axis=1))
            | (df["Low"] > df[["Open", "Close"]].min(axis=1))
        )
        anomaly_rows = int(anomaly_mask.sum())

        cleaned = df.loc[valid_mask & ~anomaly_mask].copy()
        dropped_invalid = int(input_rows - len(cleaned))
        before_dedup = len(cleaned)
        cleaned = (
            cleaned.sort_values(["Ticker", "Date"], kind="stable")
            .drop_duplicates(["Ticker", "Date"], keep="last")
            .reset_index(drop=True)
        )
        duplicate_removed = int(before_dedup - len(cleaned))

        now_iso = datetime.now(timezone.utc).isoformat()
        cleaned["UpdatedAtUTC"] = now_iso
        cleaned["DataStatus"] = honest_status
        cleaned["MarketMode"] = market_mode
        cleaned["DataStream"] = "TRADING_MARKET_DATA"
        cleaned["Source"] = str(source)
        cleaned = cleaned[OHLCV_COLUMNS]

        present_tickers = set(cleaned["Ticker"].astype(str).unique())
        missing_universe = [t for t in self.universe_tickers if t not in present_tickers]

        audit = {
            "input_rows": input_rows,
            "valid_rows": len(cleaned),
            "dropped_invalid_rows": dropped_invalid,
            "duplicate_rows_removed": duplicate_removed,
            "anomaly_rows": anomaly_rows,
            "missing_universe_tickers": missing_universe,
            "data_status": honest_status,
            "market_mode": market_mode,
        }
        return cleaned, audit

    def normalize_quote(
        self,
        raw: Mapping[str, Any],
        *,
        source: str,
        data_status: str = "DELAYED",
        is_live_verified: bool = False,
        market_mode: str = "REAL_MARKET_DATA",
    ) -> dict[str, Any]:
        """Normalize a single market quote payload into the canonical Trading Market snapshot."""
        if market_mode not in VALID_MARKET_MODES:
            raise ValueError(f"market_mode không hợp lệ: {market_mode}")

        ticker = str(raw.get("ticker") or raw.get("symbol") or "").strip().upper()
        if not ticker:
            raise ValueError("Quote payload thiếu ticker/symbol.")

        close_px = _to_float(raw.get("close_price") if "close_price" in raw else raw.get("close"))
        last_px = _to_float(
            raw.get("last_price")
            if "last_price" in raw
            else raw.get("matchedPrice", raw.get("lastPrice", close_px))
        )
        if last_px is None or last_px <= 0:
            last_px = close_px
        if close_px is None or close_px <= 0:
            close_px = last_px

        open_px = _to_float(raw.get("open_price") if "open_price" in raw else raw.get("open"), last_px)
        high_px = _to_float(raw.get("high_price") if "high_price" in raw else raw.get("high"), last_px)
        low_px = _to_float(raw.get("low_price") if "low_price" in raw else raw.get("low"), last_px)
        ref_px = _to_float(
            raw.get("ref_price")
            if "ref_price" in raw
            else raw.get("refPrice", raw.get("priorClosePrice", last_px))
        )
        vol = _to_float(raw.get("volume") if "volume" in raw else raw.get("totalVol", 0.0), 0.0) or 0.0

        anomalies: list[str] = []
        if last_px is None or last_px <= 0:
            anomalies.append("MISSING_PRICE")
            honest_status = "UNAVAILABLE"
            is_supported = False
        else:
            honest_status = normalize_data_status(
                data_status,
                is_live_verified=is_live_verified,
                is_simulated=(market_mode == "SIMULATED_MARKET"),
            )
            is_supported = True
            if high_px is not None and low_px is not None and high_px < low_px:
                anomalies.append("HIGH_LT_LOW")
            if vol < 0:
                anomalies.append("NEGATIVE_VOLUME")
                vol = 0.0

        ceil_px = _to_float(raw.get("ceiling_price") if "ceiling_price" in raw else raw.get("ceiling"))
        floor_px = _to_float(raw.get("floor_price") if "floor_price" in raw else raw.get("floor"))
        if ref_px and ref_px > 0 and (ceil_px is None or floor_px is None):
            auto_floor, auto_ceil = hose_price_bounds_vnd(ref_px)
            ceil_px = ceil_px if ceil_px is not None else auto_ceil
            floor_px = floor_px if floor_px is not None else auto_floor

        chg_pct = 0.0
        if ref_px and ref_px > 0 and last_px and last_px > 0:
            chg_pct = ((last_px - ref_px) / ref_px) * 100.0

        return {
            "ticker": ticker,
            "open_price": open_px,
            "high_price": high_px,
            "low_price": low_px,
            "close_price": close_px,
            "last_price": last_px,
            "ref_price": ref_px,
            "ceiling_price": ceil_px,
            "floor_price": floor_px,
            "change_pct": round(chg_pct, 4),
            "volume": float(vol),
            "updated_at_utc": _to_utc_iso(raw.get("updated_at_utc") or raw.get("updated_at") or raw.get("timestamp")),
            "data_status": honest_status,
            "market_mode": market_mode,
            "data_stream": "TRADING_MARKET_DATA",
            "source": str(source),
            "is_supported": bool(is_supported),
            "anomaly_flags": ",".join(anomalies),
        }

    def unavailable_quote(self, ticker: str, *, source: str = "API", market_mode: str = "REAL_MARKET_DATA") -> dict[str, Any]:
        """Explicitly represent an unsupported or missing ticker instead of fabricating prices."""
        return {
            "ticker": str(ticker).strip().upper(),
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
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
            "data_status": "UNAVAILABLE",
            "market_mode": market_mode,
            "data_stream": "TRADING_MARKET_DATA",
            "source": source,
            "is_supported": False,
            "anomaly_flags": "UNSUPPORTED_OR_MISSING",
        }
