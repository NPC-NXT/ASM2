"""Vietnamese HOSE market board rules, technical indicators, and cross-ticker analytics.

All prices in the packaged CafeF dataset are quoted in thousands of VND
(price_multiplier = 1000.0). These helpers compute indicators and HOSE rules
read-only without mutating source frames.
"""
from __future__ import annotations

import math
import numpy as np
import pandas as pd

CAFEF_PRICE_MULTIPLIER = 1000.0
HOSE_PRICE_LIMIT_PCT = 0.07
TRADING_DAYS_PER_YEAR = 252.0


def hose_tick_size_vnd(price_vnd: float) -> int:
    """Return HOSE board tick size in VND for a given stock price."""
    px = float(price_vnd)
    if px < 10_000.0:
        return 10
    if px < 50_000.0:
        return 50
    return 100


def round_to_hose_tick(price_vnd: float, direction: str = "nearest") -> float:
    """Round a VND price to a valid HOSE tick size."""
    tick = hose_tick_size_vnd(price_vnd)
    if direction == "floor":
        return float(math.floor(price_vnd / tick) * tick)
    if direction == "ceil":
        return float(math.ceil(price_vnd / tick) * tick)
    return float(round(price_vnd / tick) * tick)


def hose_price_bounds_vnd(
    ref_price_vnd: float,
    limit_pct: float = HOSE_PRICE_LIMIT_PCT,
) -> tuple[float, float]:
    """Return (floor_vnd, ceiling_vnd) aligned to HOSE tick sizes within +/-7%."""
    ref = float(ref_price_vnd)
    if ref <= 0:
        return 0.0, 0.0
    raw_ceil = ref * (1.0 + limit_pct)
    raw_floor = max(10.0, ref * (1.0 - limit_pct))
    ceil_tick = hose_tick_size_vnd(raw_ceil)
    floor_tick = hose_tick_size_vnd(raw_floor)
    ceiling = float(math.floor((raw_ceil + 1e-6) / ceil_tick) * ceil_tick)
    floor_px = float(math.ceil((raw_floor - 1e-6) / floor_tick) * floor_tick)
    return max(10.0, floor_px), max(floor_px, ceiling)


def classify_vn_price_color(
    price_vnd: float,
    ref_vnd: float,
    floor_vnd: float | None = None,
    ceil_vnd: float | None = None,
) -> tuple[str, str]:
    """Return (status_label, hex_color) following Vietnamese stock board conventions."""
    if floor_vnd is None or ceil_vnd is None:
        floor_vnd, ceil_vnd = hose_price_bounds_vnd(ref_vnd)
    if ceil_vnd > 0 and price_vnd >= ceil_vnd - 1e-6:
        return "Trần", "#9333EA"  # Purple
    if floor_vnd > 0 and price_vnd <= floor_vnd + 1e-6:
        return "Sàn", "#0891B2"  # Cyan
    if price_vnd > ref_vnd + 1e-6:
        return "Tăng", "#0F7B4D"  # Green
    if price_vnd < ref_vnd - 1e-6:
        return "Giảm", "#DC2626"  # Red
    return "Tham chiếu", "#CA8A04"  # Yellow/Gold


def compute_ticker_technicals(
    df_ticker: pd.DataFrame,
    *,
    price_multiplier: float = CAFEF_PRICE_MULTIPLIER,
) -> pd.DataFrame:
    """Compute OHLCV technical indicators (MA20/50, Bollinger, RSI-14, MACD, Drawdown) for one ticker."""
    data = df_ticker.copy()
    data["Date"] = pd.to_datetime(data["Date"], errors="coerce")
    for col in ("Open", "High", "Low", "Close", "Volume"):
        data[col] = pd.to_numeric(data[col], errors="coerce")
    data = data.dropna(subset=["Date", "Close"]).sort_values("Date", kind="stable").reset_index(drop=True)
    if data.empty:
        return data

    close = data["Close"]
    data["Ref_Close"] = close.shift(1)
    data["Return_1"] = close.pct_change()
    data["Change_Pct"] = data["Return_1"] * 100.0
    data["MA20"] = close.rolling(20, min_periods=5).mean()
    data["MA50"] = close.rolling(50, min_periods=10).mean()
    std20 = close.rolling(20, min_periods=5).std(ddof=1)
    data["BB_Upper"] = data["MA20"] + 2.0 * std20
    data["BB_Lower"] = data["MA20"] - 2.0 * std20

    # Wilder-style EMA RSI(14) matching Vietstock / TradingView
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    data["RSI_14"] = np.where(avg_loss == 0.0, np.where(avg_gain > 0, 100.0, 50.0), 100.0 - (100.0 / (1.0 + rs)))
    data.loc[close.index[:13], "RSI_14"] = np.nan

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    data["MACD"] = ema12 - ema26
    data["MACD_Signal"] = data["MACD"].ewm(span=9, adjust=False).mean()
    data["MACD_Hist"] = data["MACD"] - data["MACD_Signal"]

    peak = close.cummax()
    data["Drawdown_Pct"] = (close / peak - 1.0) * 100.0
    data["Volatility_20_Ann_Pct"] = data["Return_1"].rolling(20, min_periods=10).std(ddof=1) * math.sqrt(TRADING_DAYS_PER_YEAR) * 100.0
    data["Volume_MA20"] = data["Volume"].rolling(20, min_periods=5).mean()
    data["Close_VND"] = close * price_multiplier
    data["GTGD_Ty_VND"] = close * price_multiplier * data["Volume"] / 1e9
    return data


def compute_period_risk_summary(tech_df: pd.DataFrame) -> dict[str, float]:
    """Compute stock risk & return summary metrics over the selected window."""
    if tech_df.empty or len(tech_df) < 2:
        return {
            "total_return_pct": 0.0,
            "cagr_pct": np.nan,
            "ann_vol_pct": np.nan,
            "sharpe": np.nan,
            "max_drawdown_pct": 0.0,
            "var_95_pct": np.nan,
            "avg_gtgd_ty": 0.0,
        }
    rets = tech_df["Return_1"].replace([np.inf, -np.inf], np.nan).dropna()
    n_obs = len(rets)
    first_px = float(tech_df["Close"].iloc[0])
    last_px = float(tech_df["Close"].iloc[-1])
    total_ret = (last_px / first_px - 1.0) if first_px > 0 else 0.0
    cagr = ((1.0 + total_ret) ** (TRADING_DAYS_PER_YEAR / max(n_obs, 1)) - 1.0) if (1.0 + total_ret) > 0 and n_obs > 0 else np.nan
    std_d = float(rets.std(ddof=1)) if n_obs > 1 else np.nan
    ann_vol = std_d * math.sqrt(TRADING_DAYS_PER_YEAR) if np.isfinite(std_d) else np.nan
    sharpe = (float(rets.mean()) / std_d * math.sqrt(TRADING_DAYS_PER_YEAR)) if (np.isfinite(std_d) and std_d > 0) else np.nan
    peak = tech_df["Close"].cummax()
    mdd = float((tech_df["Close"] / peak - 1.0).min())
    var_95 = float(np.quantile(rets, 0.05)) if n_obs >= 10 else np.nan
    avg_gtgd = float(tech_df["GTGD_Ty_VND"].mean()) if "GTGD_Ty_VND" in tech_df else 0.0
    return {
        "total_return_pct": total_ret * 100.0,
        "cagr_pct": cagr * 100.0 if np.isfinite(cagr) else np.nan,
        "ann_vol_pct": ann_vol * 100.0 if np.isfinite(ann_vol) else np.nan,
        "sharpe": sharpe,
        "max_drawdown_pct": mdd * 100.0,
        "var_95_pct": var_95 * 100.0 if np.isfinite(var_95) else np.nan,
        "avg_gtgd_ty": avg_gtgd,
    }


def build_market_board_snapshot(
    raw: pd.DataFrame,
    *,
    price_multiplier: float = CAFEF_PRICE_MULTIPLIER,
) -> pd.DataFrame:
    """Build an SSI/FireAnt-style HOSE price board snapshot across all tickers."""
    required = {"Date", "Ticker", "Open", "High", "Low", "Close", "Volume"}
    if raw.empty or not required.issubset(raw.columns):
        return pd.DataFrame()

    df = raw[list(required)].copy()
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df["Ticker"] = df["Ticker"].astype("string").str.strip().str.upper()
    for col in ("Open", "High", "Low", "Close", "Volume"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["Date", "Ticker", "Close"]).sort_values(["Ticker", "Date"], kind="stable")

    rows: list[dict] = []
    for ticker, grp in df.groupby("Ticker", sort=True):
        grp = grp.reset_index(drop=True)
        last = grp.iloc[-1]
        ref_raw = float(grp.iloc[-2]["Close"]) if len(grp) > 1 else float(last["Close"])
        ref_vnd = ref_raw * price_multiplier
        floor_vnd, ceil_vnd = hose_price_bounds_vnd(ref_vnd)
        close_vnd = float(last["Close"]) * price_multiplier
        diff_vnd = close_vnd - ref_vnd
        chg_pct = (diff_vnd / ref_vnd * 100.0) if ref_vnd > 0 else 0.0
        status, _ = classify_vn_price_color(close_vnd, ref_vnd, floor_vnd, ceil_vnd)

        tail_252 = grp.tail(252)
        high_52w = float(tail_252["High"].max()) * price_multiplier
        low_52w = float(tail_252["Low"].min()) * price_multiplier

        # Quick RSI-14 on last 60 rows
        tail_60 = grp.tail(60).copy()
        tech = compute_ticker_technicals(tail_60, price_multiplier=price_multiplier)
        rsi_val = float(tech["RSI_14"].iloc[-1]) if not tech.empty and pd.notna(tech["RSI_14"].iloc[-1]) else np.nan
        ma20_vnd = float(tech["MA20"].iloc[-1]) * price_multiplier if not tech.empty and pd.notna(tech["MA20"].iloc[-1]) else np.nan

        vol = float(last["Volume"]) if pd.notna(last["Volume"]) else 0.0
        gtgd_ty = close_vnd * vol / 1e9
        vol_ma20 = float(tail_60["Volume"].tail(20).mean()) if not tail_60.empty else 0.0
        vol_ratio = (vol / vol_ma20) if vol_ma20 > 0 else np.nan

        rows.append({
            "Mã CP": str(ticker),
            "Ngày": last["Date"].strftime("%d/%m/%Y"),
            "Trạng thái": status,
            "Tham chiếu": round(ref_vnd, 0),
            "Trần (+7%)": round(ceil_vnd, 0),
            "Sàn (-7%)": round(floor_vnd, 0),
            "Mở cửa": round(float(last["Open"]) * price_multiplier, 0),
            "Cao nhất": round(float(last["High"]) * price_multiplier, 0),
            "Thấp nhất": round(float(last["Low"]) * price_multiplier, 0),
            "Đóng cửa": round(close_vnd, 0),
            "+/- (VND)": round(diff_vnd, 0),
            "% Thay đổi": round(chg_pct, 2),
            "KLGD": int(round(vol)),
            "GTGD (Tỷ)": round(gtgd_ty, 2),
            "KL / TB20": round(vol_ratio, 2) if np.isfinite(vol_ratio) else np.nan,
            "RSI(14)": round(rsi_val, 1) if np.isfinite(rsi_val) else np.nan,
            "MA20 (VND)": round(ma20_vnd, 0) if np.isfinite(ma20_vnd) else np.nan,
            "Đỉnh 52T": round(high_52w, 0),
            "Đáy 52T": round(low_52w, 0),
        })
    return pd.DataFrame(rows)


def compute_cross_ticker_comparison(
    raw: pd.DataFrame,
    tickers: list[str],
    days: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (normalized_base100_long_df, daily_return_corr_df) for selected tickers."""
    clean_tickers = [str(t).strip().upper() for t in tickers if str(t).strip()]
    if not clean_tickers:
        return pd.DataFrame(), pd.DataFrame()

    df = raw[raw["Ticker"].astype(str).str.upper().isin(clean_tickers)].copy()
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df["Close"] = pd.to_numeric(df["Close"], errors="coerce")
    df = df.dropna(subset=["Date", "Ticker", "Close"]).sort_values(["Date", "Ticker"], kind="stable")
    if df.empty:
        return pd.DataFrame(), pd.DataFrame()

    if days is not None:
        max_dt = df["Date"].max()
        df = df[df["Date"] >= max_dt - pd.Timedelta(days=days)]

    wide = df.pivot_table(index="Date", columns="Ticker", values="Close", aggfunc="last").sort_index()
    if wide.empty:
        return pd.DataFrame(), pd.DataFrame()

    # Normalize each ticker to 100 at its first valid point in the window
    norm = wide.apply(lambda s: (s / s.dropna().iloc[0]) * 100.0 if s.dropna().shape[0] else s)
    norm_long = (
        norm.reset_index()
        .melt(id_vars="Date", var_name="Ticker", value_name="Index_100")
        .dropna(subset=["Index_100"])
    )
    ret_corr = wide.pct_change().corr()
    return norm_long, ret_corr
