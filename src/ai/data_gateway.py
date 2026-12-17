"""Read-only, controlled data access layer connecting HOSE AI Assistant to live HOSE Analytics data."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from src.data.cache import (
    build_conditional_features_cached,
    build_market_board_snapshot_cached,
    load_processed_cached,
)
from src.data.database import AnalyticsDB, DEFAULT_DB_PATH
from src.data.research import PROCESSED_PATH, PROJECT_ROOT, STAGING_PATH, get_active_universe_tickers
from src.features.market_board import (
    CAFEF_PRICE_MULTIPLIER,
    classify_vn_price_color,
    compute_cross_ticker_comparison,
    compute_period_risk_summary,
    compute_ticker_technicals,
    hose_price_bounds_vnd,
)
from src.models.supervised import MODEL_DIR


class HOSEDataGateway:
    """Strict read-only analytical gateway (never mutates DBs, raw files, or executes real orders)."""

    def __init__(
        self,
        *,
        processed_path: str | Path = PROCESSED_PATH,
        clustering_dir: str | Path | None = None,
        model_dir: str | Path = MODEL_DIR,
        analytics_db_path: str | Path = DEFAULT_DB_PATH,
    ):
        self.processed_path = Path(processed_path)
        self.clustering_dir = Path(clustering_dir) if clustering_dir else (PROJECT_ROOT / "artifacts" / "clustering")
        self.model_dir = Path(model_dir)
        self.analytics_db_path = Path(analytics_db_path)

    def _load_frame(self) -> pd.DataFrame:
        if self.processed_path.resolve() == PROCESSED_PATH.resolve():
            df = load_processed_cached()
        else:
            from src.data.research import load_processed

            df = load_processed(self.processed_path, staging_path=None)
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
        df["Ticker"] = df["Ticker"].astype("string").str.strip().str.upper()
        return df.dropna(subset=["Date", "Ticker", "Close"]).sort_values(["Ticker", "Date"], kind="stable")

    def list_available_tickers(self) -> list[str]:
        try:
            if self.processed_path.resolve() == PROCESSED_PATH.resolve():
                from src.data.cache import get_active_universe_tickers_cached

                return get_active_universe_tickers_cached(self.processed_path)
            return sorted(self._load_frame()["Ticker"].dropna().astype(str).unique().tolist())
        except Exception:
            return []

    def get_market_overview_context(self, *, days: int = 183) -> dict[str, Any]:
        """Compute HOSE market breadth, leaders, highest volatility & top return over window."""
        df = self._load_frame()
        if df.empty:
            return {"found": False, "data_status": "UNAVAILABLE"}

        max_dt = df["Date"].max()
        min_dt = df["Date"].min()
        win_df = df if days is None else df[df["Date"] >= max_dt - pd.Timedelta(days=int(days))]

        per_ticker: list[dict[str, Any]] = []
        for sym, grp in win_df.groupby("Ticker", sort=True):
            tech = compute_ticker_technicals(grp, price_multiplier=CAFEF_PRICE_MULTIPLIER)
            if tech.empty:
                continue
            risk = compute_period_risk_summary(tech)
            last_row = tech.iloc[-1]
            prev_row = tech.iloc[-2] if len(tech) > 1 else last_row
            c_vnd = float(last_row["Close"]) * CAFEF_PRICE_MULTIPLIER
            r_vnd = float(prev_row["Close"]) * CAFEF_PRICE_MULTIPLIER
            day_chg = ((c_vnd - r_vnd) / r_vnd * 100.0) if r_vnd > 0 else 0.0
            per_ticker.append(
                {
                    "Ticker": str(sym),
                    "Close_VND": round(c_vnd, 0),
                    "Day_Chg_Pct": round(day_chg, 2),
                    "Period_Return_Pct": round(float(risk["total_return_pct"]), 2),
                    "Ann_Vol_Pct": round(float(risk["ann_vol_pct"]), 2) if np.isfinite(risk["ann_vol_pct"]) else 0.0,
                    "Max_Drawdown_Pct": round(float(risk["max_drawdown_pct"]), 2),
                    "Avg_Turnover_Bn": round(float(risk["avg_gtgd_ty"]), 2),
                    "Last_Turnover_Bn": round(float(last_row["GTGD_Ty_VND"]), 2),
                }
            )
        board = pd.DataFrame(per_ticker)
        if board.empty:
            return {"found": False, "data_status": "UNAVAILABLE"}

        n_adv = int((board["Day_Chg_Pct"] > 0.05).sum())
        n_dec = int((board["Day_Chg_Pct"] < -0.05).sum())
        n_flat = len(board) - n_adv - n_dec
        return {
            "found": True,
            "ticker_count": len(board),
            "tickers": board["Ticker"].tolist(),
            "period_start": (max_dt - pd.Timedelta(days=int(days))).strftime("%Y-%m-%d") if days else min_dt.strftime("%Y-%m-%d"),
            "latest_date": max_dt.strftime("%Y-%m-%d"),
            "source": "CafeF OHLCV (Processed + Staging)" if STAGING_PATH.exists() else "CafeF OHLCV (Processed)",
            "data_status": "HISTORICAL",
            "advancers": n_adv,
            "decliners": n_dec,
            "unchanged": n_flat,
            "total_last_turnover_bn": round(float(board["Last_Turnover_Bn"].sum()), 2),
            "top_day_gainers": board.sort_values("Day_Chg_Pct", ascending=False).head(5).to_dict("records"),
            "top_day_losers": board.sort_values("Day_Chg_Pct", ascending=True).head(5).to_dict("records"),
            "top_period_return": board.sort_values("Period_Return_Pct", ascending=False).head(5).to_dict("records"),
            "top_volatility": board.sort_values("Ann_Vol_Pct", ascending=False).head(5).to_dict("records"),
            "top_turnover": board.sort_values("Avg_Turnover_Bn", ascending=False).head(5).to_dict("records"),
        }

    def analyze_stock(self, ticker: str, *, days: int | None = 183) -> dict[str, Any]:
        """Compute verified 7-section stock dossier directly from project OHLCV dataset."""
        sym = str(ticker or "").strip().upper()
        if not sym:
            return {"found": False, "ticker": sym, "data_status": "UNAVAILABLE"}
        df = self._load_frame()
        sub = df[df["Ticker"].eq(sym)].sort_values("Date", kind="stable")
        if sub.empty:
            return {
                "found": False,
                "ticker": sym,
                "available_sample": sorted(df["Ticker"].unique().tolist())[:15],
                "data_status": "UNAVAILABLE",
            }

        tech_all = compute_ticker_technicals(sub, price_multiplier=CAFEF_PRICE_MULTIPLIER)
        max_dt = tech_all["Date"].max()
        tech = tech_all if days is None else tech_all[tech_all["Date"] >= max_dt - pd.Timedelta(days=int(days))]
        if len(tech) < 2:
            tech = tech_all

        risk = compute_period_risk_summary(tech)
        last = tech.iloc[-1]
        prev = tech.iloc[-2] if len(tech) > 1 else last
        close_vnd = float(last["Close"]) * CAFEF_PRICE_MULTIPLIER
        ref_vnd = float(prev["Close"]) * CAFEF_PRICE_MULTIPLIER
        floor_vnd, ceil_vnd = hose_price_bounds_vnd(ref_vnd)
        status_vi, _ = classify_vn_price_color(close_vnd, ref_vnd, floor_vnd, ceil_vnd)
        day_chg_pct = ((close_vnd - ref_vnd) / ref_vnd * 100.0) if ref_vnd > 0 else 0.0

        tail_252 = tech_all.tail(252)
        high_52w = float(tail_252["High"].max()) * CAFEF_PRICE_MULTIPLIER
        low_52w = float(tail_252["Low"].min()) * CAFEF_PRICE_MULTIPLIER
        ma20 = float(last["MA20"]) * CAFEF_PRICE_MULTIPLIER if pd.notna(last["MA20"]) else None
        ma50 = float(last["MA50"]) * CAFEF_PRICE_MULTIPLIER if pd.notna(last["MA50"]) else None
        rsi14 = float(last["RSI_14"]) if pd.notna(last["RSI_14"]) else None
        macd = float(last["MACD"]) if pd.notna(last["MACD"]) else None
        macd_sig = float(last["MACD_Signal"]) if pd.notna(last["MACD_Signal"]) else None

        avg_vol_20 = float(tech["Volume"].tail(20).mean())
        last_vol = float(last["Volume"])
        vol_ratio = (last_vol / avg_vol_20) if avg_vol_20 > 0 else 1.0

        chart_df = tech.tail(60)[["Date", "Open", "High", "Low", "Close", "Volume"]].copy()
        for col in ("Open", "High", "Low", "Close"):
            chart_df[col] = (chart_df[col] * CAFEF_PRICE_MULTIPLIER).round(0)
        chart_records = [
            {
                "Date": r.Date.strftime("%d/%m/%Y"),
                "Open": float(r.Open),
                "High": float(r.High),
                "Low": float(r.Low),
                "Close": float(r.Close),
                "Volume": float(r.Volume),
            }
            for r in chart_df.itertuples(index=False)
        ]

        live_quote: dict[str, Any] | None = None
        try:
            from src.market_data import DEFAULT_MARKET_CACHE_DB, MarketDataCache

            if Path(DEFAULT_MARKET_CACHE_DB).exists():
                q_live = MarketDataCache(DEFAULT_MARKET_CACHE_DB).get_quote(sym, market_mode="REAL_MARKET_DATA")
                if q_live and q_live.get("is_supported") and q_live.get("last_price") and str(q_live.get("data_status")) == "REAL_TIME":
                    live_quote = {
                        "last_price_vnd": round(float(q_live["last_price"]), 0),
                        "ref_price_vnd": round(float(q_live.get("ref_price") or q_live["last_price"]), 0),
                        "change_pct": round(float(q_live.get("change_pct") or 0.0), 2),
                        "volume": int(round(float(q_live.get("volume") or 0.0))),
                        "source": str(q_live.get("source") or "Live API"),
                        "updated_at_utc": str(q_live.get("updated_at_utc") or ""),
                    }
        except Exception:
            live_quote = None

        return {
            "found": True,
            "ticker": sym,
            "live_quote": live_quote,
            "sessions": int(len(tech)),
            "date_start": tech["Date"].min().strftime("%Y-%m-%d"),
            "date_end": tech["Date"].max().strftime("%Y-%m-%d"),
            "latest_date": max_dt.strftime("%Y-%m-%d"),
            "source": "CafeF OHLCV (Processed + Staging)" if STAGING_PATH.exists() else "CafeF OHLCV (Processed)",
            "data_status": "HISTORICAL",
            "close_vnd": round(close_vnd, 0),
            "ref_vnd": round(ref_vnd, 0),
            "floor_vnd": round(floor_vnd, 0),
            "ceiling_vnd": round(ceil_vnd, 0),
            "session_status": status_vi,
            "day_chg_pct": round(day_chg_pct, 2),
            "high_52w_vnd": round(high_52w, 0),
            "low_52w_vnd": round(low_52w, 0),
            "total_return_pct": round(float(risk["total_return_pct"]), 2),
            "cagr_pct": round(float(risk["cagr_pct"]), 2) if np.isfinite(risk["cagr_pct"]) else None,
            "ann_vol_pct": round(float(risk["ann_vol_pct"]), 2) if np.isfinite(risk["ann_vol_pct"]) else None,
            "sharpe": round(float(risk["sharpe"]), 2) if np.isfinite(risk["sharpe"]) else None,
            "max_drawdown_pct": round(float(risk["max_drawdown_pct"]), 2),
            "var_95_pct": round(float(risk["var_95_pct"]), 2) if np.isfinite(risk["var_95_pct"]) else None,
            "last_volume": int(round(last_vol)),
            "avg_vol_20": int(round(avg_vol_20)),
            "vol_ratio_20": round(vol_ratio, 2),
            "avg_turnover_bn": round(float(risk["avg_gtgd_ty"]), 2),
            "last_turnover_bn": round(float(last["GTGD_Ty_VND"]), 2),
            "ma20_vnd": round(ma20, 0) if ma20 is not None else None,
            "ma50_vnd": round(ma50, 0) if ma50 is not None else None,
            "rsi_14": round(rsi14, 1) if rsi14 is not None else None,
            "macd": round(macd, 3) if macd is not None else None,
            "macd_signal": round(macd_sig, 3) if macd_sig is not None else None,
            "chart_bars": chart_records,
        }

    def compare_stocks(self, ticker_a: str, ticker_b: str, *, days: int = 183) -> dict[str, Any]:
        a_info = self.analyze_stock(ticker_a, days=days)
        b_info = self.analyze_stock(ticker_b, days=days)
        if not a_info["found"] or not b_info["found"]:
            missing = [x["ticker"] for x in (a_info, b_info) if not x["found"]]
            return {"found": False, "missing": missing, "data_status": "UNAVAILABLE"}

        df = self._load_frame()
        norm_long, ret_corr = compute_cross_ticker_comparison(df, [a_info["ticker"], b_info["ticker"]], days=days)
        corr_val = None
        if not ret_corr.empty and a_info["ticker"] in ret_corr.columns and b_info["ticker"] in ret_corr.columns:
            val = float(ret_corr.loc[a_info["ticker"], b_info["ticker"]])
            corr_val = round(val, 3) if np.isfinite(val) else None

        wide_norm = pd.DataFrame()
        if not norm_long.empty:
            wide_norm = norm_long.pivot(index="Date", columns="Ticker", values="Index_100").dropna().reset_index()
            wide_norm = wide_norm.tail(90)
        chart_rows = [
            {
                "Date": r.Date.strftime("%d/%m/%Y"),
                a_info["ticker"]: round(float(getattr(r, a_info["ticker"])), 2),
                b_info["ticker"]: round(float(getattr(r, b_info["ticker"])), 2),
            }
            for r in wide_norm.itertuples(index=False)
        ] if not wide_norm.empty else []

        return {
            "found": True,
            "stock_a": {k: v for k, v in a_info.items() if k != "chart_bars"},
            "stock_b": {k: v for k, v in b_info.items() if k != "chart_bars"},
            "correlation": corr_val,
            "days": days,
            "date_start": min(a_info["date_start"], b_info["date_start"]),
            "latest_date": max(a_info["latest_date"], b_info["latest_date"]),
            "source": a_info["source"],
            "data_status": "HISTORICAL",
            "chart_rows": chart_rows,
        }

    def get_clustering_context(
        self,
        *,
        session_clustering: Mapping[str, Any] | None = None,
        tickers_of_interest: list[str] | None = None,
    ) -> dict[str, Any]:
        """Read active interactive clustering session result or saved artifacts/clustering files."""
        if session_clustering and "cluster_cards" in session_clustering and "metadata" in session_clustering:
            meta = dict(session_clustering["metadata"])
            cards = list(session_clustering["cluster_cards"])
            pts = session_clustering.get("points")
            pair_notes = []
            if isinstance(pts, pd.DataFrame) and tickers_of_interest:
                cols = [c for c in ["Item", "Cluster_Name", "Annualized_Return_Pct", "Annualized_Volatility_Pct", "Avg_Liquidity_Ty", "Max_Drawdown_Pct"] if c in pts.columns]
                sub = pts[pts["Item"].astype(str).str.upper().isin(tickers_of_interest)][cols]
                pair_notes = sub.to_dict("records")
            return {
                "found": True,
                "source": "Interactive Clustering Session",
                "data_status": "HISTORICAL",
                "metadata": meta,
                "cluster_cards": cards,
                "ticker_details": pair_notes,
            }

        prof_p = self.clustering_dir / "cluster_profiles.csv"
        lab_p = self.clustering_dir / "clustering_labels.csv"
        feat_p = self.clustering_dir / "features_conditional.csv"
        meta_p = self.clustering_dir / "metadata.json"
        if not (prof_p.exists() and lab_p.exists()):
            return {"found": False, "data_status": "UNAVAILABLE"}

        profiles = pd.read_csv(prof_p)
        labels = pd.read_csv(lab_p)
        feats = pd.read_csv(feat_p) if feat_p.exists() else pd.DataFrame()
        meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else {}

        # Select clean default KMeans StandardScaler k=3 or first available config
        pref = labels[
            labels["Algorithm"].eq("KMeans")
            & labels["Scaler"].eq("StandardScaler")
            & labels["Parameters"].astype(str).str.contains("3", regex=False)
        ]
        if pref.empty:
            first_cfg = labels[["Feature_Set", "Algorithm", "Scaler", "Parameters"]].iloc[0]
        else:
            first_cfg = pref[["Feature_Set", "Algorithm", "Scaler", "Parameters"]].iloc[0]

        mask_l = (
            labels["Feature_Set"].eq(first_cfg["Feature_Set"])
            & labels["Algorithm"].eq(first_cfg["Algorithm"])
            & labels["Scaler"].eq(first_cfg["Scaler"])
            & labels["Parameters"].eq(first_cfg["Parameters"])
        )
        labs_cfg = labels.loc[mask_l, ["Ticker", "Cluster"]].copy()
        mask_p = (
            profiles["Feature_Set"].eq(first_cfg["Feature_Set"])
            & profiles["Algorithm"].eq(first_cfg["Algorithm"])
            & profiles["Scaler"].eq(first_cfg["Scaler"])
            & profiles["Parameters"].eq(first_cfg["Parameters"])
        )
        profs_cfg = profiles.loc[mask_p].copy()

        ticker_details: list[dict[str, Any]] = []
        if tickers_of_interest and not feats.empty:
            merged = labs_cfg.merge(feats, on="Ticker", how="left")
            sub = merged[merged["Ticker"].astype(str).str.upper().isin(tickers_of_interest)]
            ticker_details = sub.round(4).to_dict("records")

        cards = []
        for r in profs_cfg.to_dict("records"):
            members = sorted(labs_cfg.loc[labs_cfg["Cluster"].eq(r["Cluster"]), "Ticker"].astype(str).tolist())
            cards.append({**r, "members": members})

        return {
            "found": True,
            "source": "Saved Clustering Artifacts (artifacts/clustering)",
            "data_status": "HISTORICAL",
            "metadata": {
                "algorithm": str(first_cfg["Algorithm"]),
                "feature_set": str(first_cfg["Feature_Set"]),
                "scaler": str(first_cfg["Scaler"]),
                "parameters": str(first_cfg["Parameters"]),
                "period": f"{meta.get('date_min', 'N/A')} -> {meta.get('date_max', 'N/A')}",
                "n_clusters_formed": int(labs_cfg[labs_cfg["Cluster"] != -1]["Cluster"].nunique()),
                "n_items": int(len(labs_cfg)),
            },
            "cluster_cards": cards,
            "ticker_details": ticker_details,
        }

    def get_model_and_backtest_context(self, *, session_state: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Read actual saved ML evaluation metrics, feature importance, SQLite runs & active backtest."""
        out: dict[str, Any] = {
            "found": False,
            "source": "Saved Supervised Artifacts & SQLite Model Registry",
            "data_status": "HISTORICAL",
            "tasks": {},
            "registry_runs": [],
            "backtest": None,
        }
        for task in ("classification", "regression"):
            m_path = self.model_dir / f"{task}_metrics.csv"
            meta_path = self.model_dir / f"{task}_metadata.json"
            imp_path = self.model_dir / f"{task}_feature_importance.csv"
            if m_path.exists():
                out["found"] = True
                m_df = pd.read_csv(m_path)
                meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
                imp_top = pd.read_csv(imp_path).head(8).to_dict("records") if imp_path.exists() else []
                out["tasks"][task] = {
                    "metrics": m_df.round(4).to_dict("records"),
                    "metadata": meta,
                    "top_features": imp_top,
                }
        if self.analytics_db_path.exists():
            try:
                runs = AnalyticsDB(self.analytics_db_path).list_model_runs(limit=10)
                if not runs.empty:
                    out["found"] = True
                    out["registry_runs"] = runs.head(5).to_dict("records")
            except Exception:
                pass
        if session_state and session_state.get("phase2_backtest"):
            bt = session_state["phase2_backtest"]
            out["backtest"] = {
                "model": bt.get("model"),
                "is_hose": bt.get("is_hose"),
                "metrics": bt.get("metrics"),
            }
        return out

    def get_data_quality_context(self) -> dict[str, Any]:
        """Compute non-destructive quality diagnostics across Processed + Staging."""
        df = self._load_frame()
        if df.empty:
            return {"found": False, "data_status": "UNAVAILABLE"}

        num = df[["Open", "High", "Low", "Close", "Volume"]].apply(pd.to_numeric, errors="coerce")
        dup_rows = int(df.duplicated(["Ticker", "Date"], keep=False).sum())
        bad_ohlc = int(
            (
                (num["High"] < num["Open"])
                | (num["High"] < num["Close"])
                | (num["Low"] > num["Open"])
                | (num["Low"] > num["Close"])
                | (num[["Open", "High", "Low", "Close"]] <= 0).any(axis=1)
            ).fillna(False).sum()
        )
        neg_vol = int((num["Volume"] < 0).fillna(False).sum())
        total_cells = max(int(df.shape[0] * df.shape[1]), 1)
        missing_cells = int(df.isna().sum().sum())
        completeness_pct = round((1.0 - missing_cells / total_cells) * 100.0, 2)
        clean_rows = len(df) - max(dup_rows, bad_ohlc, neg_vol)

        return {
            "found": True,
            "total_rows": int(len(df)),
            "ticker_count": int(df["Ticker"].nunique()),
            "date_start": df["Date"].min().strftime("%Y-%m-%d"),
            "latest_date": df["Date"].max().strftime("%Y-%m-%d"),
            "completeness_pct": completeness_pct,
            "missing_cells": missing_cells,
            "duplicate_rows": dup_rows,
            "invalid_ohlc_rows": bad_ohlc,
            "negative_volume_rows": neg_vol,
            "clean_rows": int(max(clean_rows, 0)),
            "has_staging": STAGING_PATH.exists(),
            "source": "Processed + Staging OHLCV Audit",
            "data_status": "HISTORICAL",
        }
