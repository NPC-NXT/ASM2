"""Cost-aware, long-only research backtest and paper-trading journal.

This module does not connect to a broker and never sends real orders.
Provides:
  1. Fast signal backtest (`backtest_direction_signals`) with HOSE 0.1% sell tax
     and equal-weight Buy & Hold benchmark.
  2. HOSE realistic event-driven backtest (`backtest_hose_realistic`) modeling:
     - Signal at Close[t] -> Execution at Open[t+1] (no close execution look-ahead)
     - HOSE board lot size = 100 shares
     - HOSE daily price limit (+/-7% ceiling/floor execution blocks)
     - T+2.5 settlement holding lock (configurable settlement sessions)
     - Brokerage fee, slippage, and Vietnam 0.1% securities sell tax
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd

from src.logging_utils import get_logger

logger = get_logger("hose_analytics.paper")
TRADING_DAYS_PER_YEAR = 252.0
HOSE_LOT_SIZE = 100
_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def _sanitize_csv_text(series: pd.Series) -> pd.Series:
    """Prevent CSV formula injection on string fields written to disk."""
    def _clean(val):
        if pd.isna(val):
            return val
        text = str(val)
        return f"'{text}" if text.startswith(_FORMULA_PREFIXES) else text
    return series.map(_clean)


def _risk_metrics(daily: pd.DataFrame, initial_capital: float) -> dict[str, float]:
    returns = daily["Net_Return"]
    n_obs = int(len(daily))
    active_mask = daily["Active_Tickers"] > 0
    active_returns = returns.loc[active_mask]
    gains = float(returns[returns > 0].sum())
    losses = float(-returns[returns < 0].sum())

    total_return = float(daily["Equity"].iloc[-1] - 1.0) if n_obs else 0.0
    benchmark_return = float(daily["Benchmark_Equity"].iloc[-1] - 1.0) if n_obs else 0.0
    max_dd = float(daily["Drawdown"].min()) if n_obs else 0.0

    std_daily = float(returns.std(ddof=1)) if n_obs > 1 else np.nan
    sharpe = (
        float((returns.mean() / std_daily) * np.sqrt(TRADING_DAYS_PER_YEAR))
        if n_obs > 1 and np.isfinite(std_daily) and std_daily > 0
        else np.nan
    )
    downside = returns[returns < 0]
    downside_std = float(np.sqrt((downside ** 2).mean())) if len(downside) > 0 else np.nan
    sortino = (
        float((returns.mean() / downside_std) * np.sqrt(TRADING_DAYS_PER_YEAR))
        if np.isfinite(downside_std) and downside_std > 0
        else np.nan
    )
    cagr = (
        float(daily["Equity"].iloc[-1] ** (TRADING_DAYS_PER_YEAR / n_obs) - 1.0)
        if n_obs > 0 and daily["Equity"].iloc[-1] > 0
        else np.nan
    )
    calmar = float(cagr / abs(max_dd)) if np.isfinite(cagr) and max_dd < 0 else np.nan

    return {
        "observations": n_obs,
        "active_days": int(active_mask.sum()),
        "total_return": total_return,
        "benchmark_return": benchmark_return,
        "excess_return": total_return - benchmark_return,
        "cagr": cagr,
        "sharpe_ratio": sharpe,
        "sortino_ratio": sortino,
        "calmar_ratio": calmar,
        "win_rate_daily": float((returns > 0).mean()) if n_obs else np.nan,
        "win_rate_active_days": float((active_returns > 0).mean()) if len(active_returns) else np.nan,
        "profit_factor": float(gains / losses) if losses > 0 else np.nan,
        "max_drawdown": max_dd,
        "avg_daily_turnover": float(daily["Turnover"].mean()) if n_obs and "Turnover" in daily else 0.0,
        "total_cost_drag": float(daily["Trading_Cost"].sum()) if n_obs and "Trading_Cost" in daily else 0.0,
        "final_capital_vnd": float(initial_capital * (1.0 + total_return)),
        "initial_capital": float(initial_capital),
    }


def backtest_direction_signals(
    frame: pd.DataFrame,
    probability_col: str = "Probability_Up",
    threshold: float = 0.60,
    fee_bps: float = 15.0,
    slippage_bps: float = 10.0,
    max_position: float = 0.10,
    sell_tax_bps: float = 10.0,
    initial_capital: float = 100_000_000.0,
) -> tuple[pd.DataFrame, dict]:
    required = {"Date", "Ticker", probability_col, "Target_Next_Return"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Thiếu cột: {', '.join(sorted(missing))}")
    if not 0.5 <= threshold <= 1:
        raise ValueError("threshold phải nằm trong [0.5, 1].")
    if not 0 < max_position <= 1:
        raise ValueError("max_position phải thuộc (0, 1].")
    if fee_bps < 0 or slippage_bps < 0 or sell_tax_bps < 0:
        raise ValueError("Phí, trượt giá và thuế bán không được âm.")

    data = frame.copy()
    data["Date"] = pd.to_datetime(data["Date"], errors="coerce")
    data[probability_col] = pd.to_numeric(data[probability_col], errors="coerce")
    data["Target_Next_Return"] = pd.to_numeric(data["Target_Next_Return"], errors="coerce")
    data = data.dropna(subset=["Date", "Ticker", probability_col, "Target_Next_Return"])
    data = data.sort_values(["Date", "Ticker"]).reset_index(drop=True)
    data["Signal"] = (data[probability_col] >= threshold).astype(int)

    active_count = data.groupby("Date")["Signal"].transform("sum").clip(lower=1)
    data["Weight"] = np.where(data["Signal"].eq(1), np.minimum(1.0 / active_count, max_position), 0.0)
    data["Gross_Return_Contribution"] = data["Weight"] * data["Target_Next_Return"]

    delta_weight = data.groupby("Ticker")["Weight"].diff().fillna(data["Weight"])
    data["Buy_Turnover"] = delta_weight.clip(lower=0.0)
    data["Sell_Turnover"] = (-delta_weight).clip(lower=0.0)
    data["Turnover"] = data["Buy_Turnover"] + data["Sell_Turnover"]

    buy_cost_rate = (fee_bps + slippage_bps) / 10000.0
    sell_cost_rate = (fee_bps + slippage_bps + sell_tax_bps) / 10000.0
    data["Cost"] = data["Buy_Turnover"] * buy_cost_rate + data["Sell_Turnover"] * sell_cost_rate
    data["Net_Return_Contribution"] = data["Gross_Return_Contribution"] - data["Cost"]

    daily = data.groupby("Date", as_index=False).agg(
        Gross_Return=("Gross_Return_Contribution", "sum"),
        Trading_Cost=("Cost", "sum"),
        Net_Return=("Net_Return_Contribution", "sum"),
        Turnover=("Turnover", "sum"),
        Active_Tickers=("Signal", "sum"),
        Benchmark_Return=("Target_Next_Return", "mean"),
    )
    daily["Equity"] = (1.0 + daily["Net_Return"]).cumprod()
    daily["Benchmark_Equity"] = (1.0 + daily["Benchmark_Return"]).cumprod()
    daily["Peak"] = daily["Equity"].cummax()
    daily["Drawdown"] = daily["Equity"] / daily["Peak"] - 1.0

    metrics = {
        **_risk_metrics(daily, initial_capital),
        "mode": "close_to_close_signal",
        "fee_bps": float(fee_bps),
        "slippage_bps": float(slippage_bps),
        "sell_tax_bps": float(sell_tax_bps),
        "threshold": float(threshold),
        "max_position": float(max_position),
    }
    return daily, metrics


def backtest_hose_realistic(
    frame: pd.DataFrame,
    probability_col: str = "Probability_Up",
    threshold: float = 0.55,
    fee_bps: float = 15.0,
    slippage_bps: float = 10.0,
    sell_tax_bps: float = 10.0,
    max_position: float = 0.15,
    initial_capital: float = 100_000_000.0,
    settlement_days: int = 2,
    price_limit_pct: float = 0.07,
    price_multiplier: float = 1000.0,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Event-driven HOSE exchange backtest:
    - Signal generated at Close[t] -> filled at Open[t+1]
    - Enforces 100-share HOSE lot size
    - Enforces T+2 settlement lock before selling newly bought lots
    - Blocks buys at ceiling (+7%) and sells at floor (-7%)
    - Applies brokerage fee, slippage, and Vietnam 0.1% sell tax
    """
    required = {
        "Date", "Target_Next_Date", "Ticker", probability_col,
        "Close", "Target_Next_Open", "Target_Next_Close", "Target_Next_Return",
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Thiếu cột cho HOSE backtest: {', '.join(sorted(missing))}")
    if not 0.5 <= threshold <= 1.0:
        raise ValueError("threshold phải nằm trong [0.5, 1].")
    if not 0 < max_position <= 1.0:
        raise ValueError("max_position phải thuộc (0, 1].")
    if settlement_days < 0:
        raise ValueError("settlement_days không được âm.")

    data = frame.copy()
    data["Date"] = pd.to_datetime(data["Date"], errors="coerce")
    data["Target_Next_Date"] = pd.to_datetime(data["Target_Next_Date"], errors="coerce")
    for col in [probability_col, "Close", "Target_Next_Open", "Target_Next_Close", "Target_Next_Return"]:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    data = data.dropna(subset=list(required)).sort_values(["Target_Next_Date", "Ticker"]).reset_index(drop=True)

    fee_rate = fee_bps / 10000.0
    slip_rate = slippage_bps / 10000.0
    tax_rate = sell_tax_bps / 10000.0

    cash = float(initial_capital)
    # Each lot: {"qty": int, "buy_idx": int, "cost_px": float}
    lots: dict[str, list[dict]] = {}
    last_known_price: dict[str, float] = {}
    trades: list[dict] = []
    daily_rows: list[dict] = []

    blocked_ceiling = 0
    blocked_floor = 0
    blocked_t_plus = 0
    total_fees_vnd = 0.0
    total_tax_vnd = 0.0
    prev_nav = float(initial_capital)

    grouped = list(data.groupby("Target_Next_Date", sort=True))
    for session_idx, (exec_date, day_df) in enumerate(grouped):
        day_map = {
            str(r.Ticker): r
            for r in day_df.itertuples(index=False)
        }
        day_traded_value = 0.0
        day_cost_vnd = 0.0

        # 1) SELL pass: exit positions whose signal dropped below threshold (subject to T+2 & floor lock)
        for ticker in sorted(list(lots.keys())):
            ticker_lots = lots[ticker]
            if not ticker_lots:
                continue
            row = day_map.get(ticker)
            if row is None:
                continue
            prob = float(getattr(row, probability_col))
            if prob >= threshold:
                continue

            ref_close = float(row.Close)
            open_px = float(row.Target_Next_Open)
            # Floor lock check ("trắng bên mua")
            if open_px <= ref_close * (1.0 - price_limit_pct + 0.001):
                blocked_floor += 1
                continue

            sellable = [lot for lot in ticker_lots if session_idx - lot["buy_idx"] >= settlement_days]
            locked = [lot for lot in ticker_lots if session_idx - lot["buy_idx"] < settlement_days]
            if not sellable:
                blocked_t_plus += 1
                continue

            sell_qty = sum(lot["qty"] for lot in sellable)
            fill_px_vnd = open_px * price_multiplier * (1.0 - slip_rate)
            gross_vnd = sell_qty * fill_px_vnd
            fee_vnd = gross_vnd * fee_rate
            tax_vnd = gross_vnd * tax_rate
            proceeds_vnd = gross_vnd - fee_vnd - tax_vnd

            cash += proceeds_vnd
            total_fees_vnd += fee_vnd
            total_tax_vnd += tax_vnd
            day_traded_value += gross_vnd
            day_cost_vnd += fee_vnd + tax_vnd
            lots[ticker] = locked

            trades.append({
                "Date": exec_date,
                "Ticker": ticker,
                "Side": "SELL",
                "Quantity": int(sell_qty),
                "Exec_Price_VND": round(fill_px_vnd, 1),
                "Gross_VND": round(gross_vnd, 0),
                "Fee_VND": round(fee_vnd, 0),
                "Tax_VND": round(tax_vnd, 0),
                "Probability_Up": round(prob, 4),
            })

        # Estimate pre-buy NAV at open prices
        open_equity = 0.0
        for ticker, ticker_lots in lots.items():
            qty = sum(lot["qty"] for lot in ticker_lots)
            if qty <= 0:
                continue
            row = day_map.get(ticker)
            px_vnd = (float(row.Target_Next_Open) * price_multiplier) if row is not None else last_known_price.get(ticker, 0.0)
            open_equity += qty * px_vnd
        est_nav = cash + open_equity

        # 2) BUY pass: allocate to high-probability names (subject to ceiling lock & 100-share HOSE lot)
        buy_candidates = [
            row for row in day_df.itertuples(index=False)
            if float(getattr(row, probability_col)) >= threshold
        ]
        # Rank highest probability first
        buy_candidates.sort(key=lambda r: float(getattr(r, probability_col)), reverse=True)
        n_candidates = max(1, len(buy_candidates))
        target_per_ticker = min(est_nav / n_candidates, est_nav * max_position)

        for row in buy_candidates:
            ticker = str(row.Ticker)
            prob = float(getattr(row, probability_col))
            ref_close = float(row.Close)
            open_px = float(row.Target_Next_Open)

            # Ceiling lock check ("trắng bên bán")
            if open_px >= ref_close * (1.0 + price_limit_pct - 0.001):
                blocked_ceiling += 1
                continue

            fill_px_vnd = open_px * price_multiplier * (1.0 + slip_rate)
            existing_qty = sum(lot["qty"] for lot in lots.get(ticker, []))
            existing_val = existing_qty * fill_px_vnd
            needed_val = max(0.0, target_per_ticker - existing_val)
            budget = min(needed_val, cash)
            cost_per_lot = fill_px_vnd * HOSE_LOT_SIZE * (1.0 + fee_rate)
            if cost_per_lot <= 0 or budget < cost_per_lot:
                continue

            n_lots = int(budget // cost_per_lot)
            buy_qty = n_lots * HOSE_LOT_SIZE
            if buy_qty < HOSE_LOT_SIZE:
                continue

            gross_vnd = buy_qty * fill_px_vnd
            fee_vnd = gross_vnd * fee_rate
            total_outflow = gross_vnd + fee_vnd
            if total_outflow > cash + 1e-6:
                continue

            cash -= total_outflow
            total_fees_vnd += fee_vnd
            day_traded_value += gross_vnd
            day_cost_vnd += fee_vnd
            lots.setdefault(ticker, []).append({
                "qty": int(buy_qty),
                "buy_idx": session_idx,
                "cost_px": fill_px_vnd,
            })

            trades.append({
                "Date": exec_date,
                "Ticker": ticker,
                "Side": "BUY",
                "Quantity": int(buy_qty),
                "Exec_Price_VND": round(fill_px_vnd, 1),
                "Gross_VND": round(gross_vnd, 0),
                "Fee_VND": round(fee_vnd, 0),
                "Tax_VND": 0.0,
                "Probability_Up": round(prob, 4),
            })

        # 3) Mark-to-market at session close
        for ticker, row in day_map.items():
            last_known_price[ticker] = float(row.Target_Next_Close) * price_multiplier

        close_equity = 0.0
        active_tickers = 0
        for ticker, ticker_lots in lots.items():
            qty = sum(lot["qty"] for lot in ticker_lots)
            if qty > 0:
                active_tickers += 1
                close_equity += qty * last_known_price.get(ticker, 0.0)

        nav = cash + close_equity
        net_ret = (nav / prev_nav - 1.0) if prev_nav > 0 else 0.0
        turnover = (day_traded_value / prev_nav) if prev_nav > 0 else 0.0
        cost_ratio = (day_cost_vnd / prev_nav) if prev_nav > 0 else 0.0
        bench_ret = float(day_df["Target_Next_Return"].mean())

        daily_rows.append({
            "Date": exec_date,
            "Cash_VND": round(cash, 0),
            "Equity_Value_VND": round(close_equity, 0),
            "NAV_VND": round(nav, 0),
            "Trading_Cost": cost_ratio,
            "Net_Return": net_ret,
            "Turnover": turnover,
            "Active_Tickers": active_tickers,
            "Benchmark_Return": bench_ret,
        })
        prev_nav = nav

    daily = pd.DataFrame(daily_rows)
    if not daily.empty:
        daily["Equity"] = daily["NAV_VND"] / float(initial_capital)
        daily["Benchmark_Equity"] = (1.0 + daily["Benchmark_Return"]).cumprod()
        daily["Peak"] = daily["Equity"].cummax()
        daily["Drawdown"] = daily["Equity"] / daily["Peak"] - 1.0
    else:
        daily = pd.DataFrame(
            columns=[
                "Date", "Cash_VND", "Equity_Value_VND", "NAV_VND", "Trading_Cost",
                "Net_Return", "Turnover", "Active_Tickers", "Benchmark_Return",
                "Equity", "Benchmark_Equity", "Peak", "Drawdown",
            ]
        )

    trades_df = pd.DataFrame(
        trades,
        columns=[
            "Date", "Ticker", "Side", "Quantity", "Exec_Price_VND",
            "Gross_VND", "Fee_VND", "Tax_VND", "Probability_Up",
        ],
    )
    metrics = {
        **_risk_metrics(daily, initial_capital),
        "mode": "hose_realistic_open_t1",
        "total_trades": int(len(trades_df)),
        "buy_trades": int((trades_df["Side"] == "BUY").sum()) if not trades_df.empty else 0,
        "sell_trades": int((trades_df["Side"] == "SELL").sum()) if not trades_df.empty else 0,
        "blocked_ceiling": int(blocked_ceiling),
        "blocked_floor": int(blocked_floor),
        "blocked_t_plus": int(blocked_t_plus),
        "total_fees_vnd": float(total_fees_vnd),
        "total_tax_vnd": float(total_tax_vnd),
        "settlement_days": int(settlement_days),
        "price_limit_pct": float(price_limit_pct),
        "lot_size": HOSE_LOT_SIZE,
        "fee_bps": float(fee_bps),
        "slippage_bps": float(slippage_bps),
        "sell_tax_bps": float(sell_tax_bps),
        "threshold": float(threshold),
        "max_position": float(max_position),
    }
    return daily, trades_df, metrics


def append_paper_journal(records: pd.DataFrame, path: str | Path) -> int:
    """Append/update a local simulation journal keyed by Date/Ticker only."""
    required = {"Date", "Ticker", "Signal", "Probability_Up"}
    missing = required - set(records.columns)
    if missing:
        raise ValueError(f"Thiếu cột nhật ký: {', '.join(sorted(missing))}")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    data = records.copy()
    data["Date"] = pd.to_datetime(data["Date"], errors="coerce")
    data["Ticker"] = _sanitize_csv_text(data["Ticker"].astype(str).str.strip().str.upper())
    if "Model" in data.columns:
        data["Model"] = _sanitize_csv_text(data["Model"].astype(str))
    data["Logged_At_UTC"] = datetime.now(timezone.utc).isoformat()
    if target.exists():
        old = pd.read_csv(target, low_memory=False)
        old["Date"] = pd.to_datetime(old["Date"], errors="coerce")
        data = pd.concat([old, data], ignore_index=True, sort=False)
    data = data.drop_duplicates(["Date", "Ticker"], keep="last").sort_values(["Date", "Ticker"])
    data.to_csv(target, index=False, encoding="utf-8-sig")
    logger.info("Updated paper trading journal at %s (%d total records)", target, len(data))
    return len(data)


def load_paper_journal(path: str | Path) -> pd.DataFrame:
    """Read saved local paper-trading journal if present."""
    target = Path(path)
    if not target.exists():
        return pd.DataFrame(columns=["Date", "Ticker", "Signal", "Probability_Up", "Model", "Logged_At_UTC"])
    df = pd.read_csv(target, low_memory=False)
    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    return df.sort_values(["Date", "Ticker"], ascending=[False, True]).reset_index(drop=True)
