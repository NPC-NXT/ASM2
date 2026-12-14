"""Shared, read-only access to processed and explicitly staged research data."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_PATH = PROJECT_ROOT / "data" / "processed" / "stock_data_processed.csv"
STAGING_PATH = PROJECT_ROOT / "data" / "staging" / "additional_stock_data.csv"
UPLOAD_HISTORY_PATH = PROJECT_ROOT / "data" / "staging" / "upload_history.jsonl"
REQUIRED = {"Date", "Ticker", "Open", "High", "Low", "Close", "Volume"}


def _parse_dates(series: pd.Series) -> pd.Series:
    """Parse ISO YYYY-MM-DD cleanly without UserWarning, falling back to dayfirst mixed formats."""
    if pd.api.types.is_datetime64_any_dtype(series):
        return series
    parsed = pd.to_datetime(series, format="ISO8601", errors="coerce")
    unresolved = series.notna() & parsed.isna()
    if unresolved.any():
        parsed.loc[unresolved] = pd.to_datetime(
            series.loc[unresolved], format="mixed", errors="coerce", dayfirst=True
        )
    return parsed


def data_fingerprint(
    processed_path: str | Path = PROCESSED_PATH,
    staging_path: str | Path = STAGING_PATH,
) -> tuple[int, int, int, int]:
    """Return (mtime_ns, size) tuple for processed & staging files for cache invalidation."""
    p = Path(processed_path)
    s = Path(staging_path)
    p_stat = p.stat() if p.exists() else None
    s_stat = s.stat() if s.exists() else None
    return (
        p_stat.st_mtime_ns if p_stat else 0,
        p_stat.st_size if p_stat else 0,
        s_stat.st_mtime_ns if s_stat else 0,
        s_stat.st_size if s_stat else 0,
    )


def merge_staging(additions: pd.DataFrame, path: str | Path = STAGING_PATH) -> int:
    """Idempotently merge validated rows into shared staging; never edit base data."""
    missing = REQUIRED - set(additions.columns)
    if missing:
        raise ValueError(f"Dữ liệu bổ sung thiếu cột: {', '.join(sorted(missing))}")
    incoming = additions.copy()
    incoming["Date"] = _parse_dates(incoming["Date"])
    incoming["Ticker"] = incoming["Ticker"].astype("string").str.strip().str.upper()
    for col in ["Open", "High", "Low", "Close", "Volume"]:
        incoming[col] = pd.to_numeric(incoming[col], errors="coerce")
    incoming = incoming.dropna(subset=list(REQUIRED))
    incoming = incoming[(incoming["Close"] > 0) & (incoming["Open"] > 0)
                        & (incoming["High"] > 0) & (incoming["Low"] > 0)
                        & (incoming["Volume"] >= 0)]
    if incoming.empty:
        raise ValueError("Không còn dòng dữ liệu hợp lệ sau chuẩn hóa.")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        old = pd.read_csv(target, low_memory=False)
        old["Date"] = _parse_dates(old["Date"])
        incoming = pd.concat([old, incoming], ignore_index=True, sort=False)
    incoming = incoming.drop_duplicates(["Ticker", "Date"], keep="last")
    incoming = incoming.sort_values(["Ticker", "Date"], kind="stable")
    incoming.to_csv(target, index=False, encoding="utf-8-sig")
    return len(incoming)


def clear_staging(path: str | Path = STAGING_PATH) -> bool:
    target = Path(path)
    if target.exists():
        target.unlink()
        return True
    return False


def load_processed(
    path: str | Path = PROCESSED_PATH,
    *,
    staging_path: str | Path | None = None,
) -> pd.DataFrame:
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"Không tìm thấy dữ liệu Processed: {source}")
    frame = pd.read_csv(source, low_memory=False)
    if staging_path is None and source.resolve() == PROCESSED_PATH.resolve():
        staged: Path | None = Path(STAGING_PATH)
    elif staging_path is not None:
        staged = Path(staging_path)
    else:
        staged = None
    if staged is not None and staged.exists():
        extra = pd.read_csv(staged, low_memory=False)
        frame = pd.concat([frame, extra], ignore_index=True, sort=False)
        if {"Ticker", "Date"}.issubset(frame.columns):
            frame["Date"] = _parse_dates(frame["Date"])
            frame["Ticker"] = frame["Ticker"].astype("string").str.strip().str.upper()
            frame = frame.drop_duplicates(["Ticker", "Date"], keep="last")
    missing = REQUIRED - set(frame.columns)
    if missing:
        raise ValueError(f"Processed thiếu cột: {', '.join(sorted(missing))}")
    frame["Date"] = _parse_dates(frame["Date"])
    frame["Ticker"] = frame["Ticker"].astype("string").str.strip().str.upper()
    return frame


def get_active_universe_tickers(
    processed_path: str | Path = PROCESSED_PATH,
    staging_path: str | Path | None = STAGING_PATH,
) -> list[str]:
    """Return all unique tickers currently available across Processed + Staging research data."""
    try:
        df = load_processed(processed_path, staging_path=staging_path)
    except Exception:
        return []
    if df.empty or "Ticker" not in df.columns:
        return []
    return sorted(df["Ticker"].dropna().astype(str).str.strip().str.upper().unique().tolist())


def analyze_ticker_batch(df: pd.DataFrame) -> pd.DataFrame:
    """Compute summary analytics per ticker for an uploaded OHLCV dataset."""
    if df.empty or not REQUIRED.issubset(df.columns):
        return pd.DataFrame(
            columns=["Mã CP", "Số dòng", "Từ ngày", "Đến ngày", "Giá cuối", "% Kỳ", "Biến động (%/năm)", "KLGD TB"]
        )
    work = df.copy()
    work["Date"] = _parse_dates(work["Date"])
    work["Ticker"] = work["Ticker"].astype("string").str.strip().str.upper()
    for col in ("Open", "High", "Low", "Close", "Volume"):
        work[col] = pd.to_numeric(work[col], errors="coerce")
    work = work.dropna(subset=["Date", "Ticker", "Close"]).sort_values(["Ticker", "Date"], kind="stable")

    rows: list[dict[str, Any]] = []
    for sym, grp in work.groupby("Ticker", sort=True):
        closes = grp["Close"].astype(float).to_numpy()
        first_c, last_c = float(closes[0]), float(closes[-1])
        period_ret_pct = ((last_c - first_c) / first_c * 100.0) if first_c > 0 else 0.0
        rets = grp["Close"].pct_change().replace([np.inf, -np.inf], np.nan).dropna()
        ann_vol_pct = float(rets.std(ddof=1) * np.sqrt(252.0) * 100.0) if len(rets) > 1 else 0.0
        rows.append(
            {
                "Mã CP": str(sym),
                "Số dòng": int(len(grp)),
                "Từ ngày": grp["Date"].min().strftime("%Y-%m-%d"),
                "Đến ngày": grp["Date"].max().strftime("%Y-%m-%d"),
                "Giá cuối": round(last_c, 2),
                "% Kỳ": round(period_ret_pct, 2),
                "Biến động (%/năm)": round(ann_vol_pct, 2),
                "KLGD TB": int(round(float(grp["Volume"].fillna(0).mean()))),
            }
        )
    return pd.DataFrame(rows)


def record_upload_event(
    *,
    filename: str,
    raw_path: str,
    tickers: list[str],
    rows_ingested: int,
    rows_excluded: int,
    total_universe_after: int,
    date_min: str,
    date_max: str,
    uploaded_by: str,
    ticker_summary: list[dict[str, Any]] | None = None,
    action: str = "MERGE_STAGING",
    path: str | Path = UPLOAD_HISTORY_PATH,
) -> dict[str, Any]:
    """Append an immutable timestamped upload/merge audit entry."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    event = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "action": str(action),
        "uploaded_by": str(uploaded_by or "local"),
        "filename": str(filename),
        "raw_path": str(raw_path),
        "tickers": list(tickers),
        "ticker_count": int(len(tickers)),
        "rows_ingested": int(rows_ingested),
        "rows_excluded": int(rows_excluded),
        "total_universe_after": int(total_universe_after),
        "date_min": str(date_min),
        "date_max": str(date_max),
        "ticker_summary": ticker_summary or [],
    }
    with target.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(event, ensure_ascii=False) + "\n")
    return event


def list_upload_events(limit: int = 100, path: str | Path = UPLOAD_HISTORY_PATH) -> pd.DataFrame:
    """Read timestamped upload history newest-first."""
    src = Path(path)
    if not src.exists():
        return pd.DataFrame(
            columns=[
                "timestamp_utc", "action", "uploaded_by", "filename", "tickers",
                "ticker_count", "rows_ingested", "rows_excluded",
                "total_universe_after", "date_min", "date_max", "raw_path",
            ]
        )
    records: list[dict[str, Any]] = []
    for line in src.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    if not records:
        return pd.DataFrame()
    df = pd.DataFrame(records[::-1][: int(limit)])
    if "tickers" in df.columns:
        df["tickers"] = df["tickers"].map(lambda v: ", ".join(v) if isinstance(v, list) else str(v))
    return df


def known_ohlc_flags(frame: pd.DataFrame) -> pd.DataFrame:
    if "Data_Quality_Flag" not in frame:
        return pd.DataFrame(columns=["Ticker", "Date"])
    flagged = frame.loc[
        frame["Data_Quality_Flag"].notna()
        & frame["Data_Quality_Flag"].astype("string").str.strip().ne(""),
        ["Ticker", "Date"],
    ].copy()
    flagged["Date"] = pd.to_datetime(flagged["Date"], errors="coerce")
    return flagged.dropna(subset=["Date"]).drop_duplicates(["Ticker", "Date"])
