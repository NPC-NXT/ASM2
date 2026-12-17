"""Streamlit-cached data and analytics loaders with automatic file-fingerprint invalidation."""
from __future__ import annotations

from pathlib import Path
import threading
import pandas as pd
import streamlit as st

from src.data.research import (
    PROCESSED_PATH,
    STAGING_PATH,
    data_fingerprint,
    known_ohlc_flags,
    load_processed,
)
from src.features.market_board import CAFEF_PRICE_MULTIPLIER, build_market_board_snapshot
from src.features.risk_features import build_conditional_features
from src.models.clustering import ClusteringRun, run_clustering
from src.visualization.charts_3d import prepare_volatility_surface_matrix

_PREWARM_STARTED = False
_PREWARM_LOCK = threading.Lock()


@st.cache_data(max_entries=8, show_spinner=False)
def _load_processed_by_fingerprint(
    fingerprint: tuple[int, int, int, int],
    path: str,
) -> pd.DataFrame:
    _ = fingerprint
    df = load_processed(Path(path))
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df["Ticker"] = df["Ticker"].astype("string").str.strip().str.upper()
    for col in ("Open", "High", "Low", "Close", "Volume"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.sort_values(["Ticker", "Date"], kind="stable").reset_index(drop=True)


def load_processed_cached(path: str | Path = PROCESSED_PATH) -> pd.DataFrame:
    """Load merged processed + staging dataset, pre-typed and pre-sorted, cached by file mtime & size."""
    fp = data_fingerprint(path, STAGING_PATH)
    return _load_processed_by_fingerprint(fp, str(path)).copy()


@st.cache_data(max_entries=8, show_spinner=False)
def _active_universe_tickers_by_fingerprint(
    fingerprint: tuple[int, int, int, int],
    path: str,
) -> tuple[str, ...]:
    frame = _load_processed_by_fingerprint(fingerprint, path)
    if frame.empty or "Ticker" not in frame.columns:
        return ()
    return tuple(sorted(frame["Ticker"].dropna().astype(str).unique().tolist()))


def get_active_universe_tickers_cached(path: str | Path = PROCESSED_PATH) -> list[str]:
    """Return sorted active HOSE + staged tickers from cached dataset (sub-millisecond)."""
    try:
        fp = data_fingerprint(path, STAGING_PATH)
        return list(_active_universe_tickers_by_fingerprint(fp, str(path)))
    except Exception:
        return []


def start_background_prewarm() -> None:
    """Warm heavy CSV dataset & scikit-learn imports once in a daemon thread so first page click is instant."""
    global _PREWARM_STARTED
    if _PREWARM_STARTED:
        return
    with _PREWARM_LOCK:
        if _PREWARM_STARTED:
            return
        _PREWARM_STARTED = True

    def _worker() -> None:
        try:
            load_processed_cached()
            get_active_universe_tickers_cached()
            build_market_board_snapshot_cached()
        except Exception:
            pass
        try:
            import sklearn.decomposition  # noqa: F401
            import sklearn.ensemble  # noqa: F401
            import joblib  # noqa: F401
        except Exception:
            pass

    threading.Thread(target=_worker, name="hose-prewarm", daemon=True).start()


@st.cache_data(max_entries=8, show_spinner=False)
def _build_features_by_fingerprint(
    fingerprint: tuple[int, int, int, int],
    path: str,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    frame = _load_processed_by_fingerprint(fingerprint, path)
    return build_conditional_features(frame, known_ohlc_flags(frame))


def build_conditional_features_cached(
    path: str | Path = PROCESSED_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    fp = data_fingerprint(path, STAGING_PATH)
    features, sensitivity, diag = _build_features_by_fingerprint(fp, str(path))
    return features.copy(), sensitivity.copy(), dict(diag)


@st.cache_data(max_entries=4, show_spinner=False)
def _run_clustering_by_fingerprint(
    fingerprint: tuple[int, int, int, int],
    path: str,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    features, _, diagnostics = _build_features_by_fingerprint(fingerprint, path)
    run: ClusteringRun = run_clustering(features, random_state=random_state)
    return features, run.labels, run.profiles, diagnostics


def run_clustering_cached(
    path: str | Path = PROCESSED_PATH,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    fp = data_fingerprint(path, STAGING_PATH)
    features, labels, profiles, diagnostics = _run_clustering_by_fingerprint(
        fp, str(path), random_state=random_state
    )
    return features.copy(), labels.copy(), profiles.copy(), dict(diagnostics)


@st.cache_data(max_entries=6, show_spinner=False)
def _build_vol_surface_by_fingerprint(
    fingerprint: tuple[int, int, int, int],
    path: str,
    top_n: int = 24,
) -> pd.DataFrame:
    frame = _load_processed_by_fingerprint(fingerprint, path)
    return prepare_volatility_surface_matrix(frame, top_n=top_n)


def build_volatility_surface_cached(
    top_n: int = 24,
    path: str | Path = PROCESSED_PATH,
) -> pd.DataFrame:
    fp = data_fingerprint(path, STAGING_PATH)
    return _build_vol_surface_by_fingerprint(fp, str(path), top_n=top_n).copy()


@st.cache_data(max_entries=6, show_spinner=False)
def _build_market_board_by_fingerprint(
    fingerprint: tuple[int, int, int, int],
    path: str,
    price_multiplier: float = CAFEF_PRICE_MULTIPLIER,
) -> pd.DataFrame:
    frame = _load_processed_by_fingerprint(fingerprint, path)
    return build_market_board_snapshot(frame, price_multiplier=price_multiplier)


def build_market_board_snapshot_cached(
    path: str | Path = PROCESSED_PATH,
    price_multiplier: float = CAFEF_PRICE_MULTIPLIER,
) -> pd.DataFrame:
    fp = data_fingerprint(path, STAGING_PATH)
    return _build_market_board_by_fingerprint(fp, str(path), price_multiplier=price_multiplier).copy()


@st.cache_data(max_entries=128, ttl=600, show_spinner=False)
def _predict_ticker_up_prob_cached(
    fingerprint: tuple[int, int, int, int],
    path: str,
    ticker_code: str,
    model_mtime: int,
) -> float | None:
    _ = model_mtime
    from src.models.supervised import predict_new_rows

    frame = _load_processed_by_fingerprint(fingerprint, path)
    recent_dates = sorted(frame["Date"].dropna().unique())[-60:]
    recent_panel = frame[frame["Date"].isin(recent_dates)]
    fc = predict_new_rows(recent_panel, "classification", ticker=ticker_code)
    if not fc.empty and "Probability_Up" in fc.columns:
        return float(fc.sort_values("Date").iloc[-1]["Probability_Up"])
    return None


def predict_ticker_up_prob_cached(
    ticker_code: str,
    model_mtime: int,
    path: str | Path = PROCESSED_PATH,
) -> float | None:
    fp = data_fingerprint(path, STAGING_PATH)
    return _predict_ticker_up_prob_cached(fp, str(path), str(ticker_code), int(model_mtime))


def clear_data_caches() -> None:
    _load_processed_by_fingerprint.clear()
    _active_universe_tickers_by_fingerprint.clear()
    _build_features_by_fingerprint.clear()
    _run_clustering_by_fingerprint.clear()
    _build_vol_surface_by_fingerprint.clear()
    _build_market_board_by_fingerprint.clear()
    _predict_ticker_up_prob_cached.clear()
