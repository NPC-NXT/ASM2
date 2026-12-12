"""Shared, read-only access to processed and explicitly staged research data."""
from __future__ import annotations

from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_PATH = PROJECT_ROOT / "data" / "processed" / "stock_data_processed.csv"
STAGING_PATH = PROJECT_ROOT / "data" / "staging" / "additional_stock_data.csv"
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


def load_processed(path: str | Path = PROCESSED_PATH) -> pd.DataFrame:
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"Không tìm thấy dữ liệu Processed: {source}")
    frame = pd.read_csv(source, low_memory=False)
    staged = Path(STAGING_PATH)
    if staged.exists():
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
