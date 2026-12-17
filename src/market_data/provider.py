"""MarketDataProvider: unifies REST, Streaming, Cache, HOSE schedule, and Research vs Trading isolation."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd

from src.data.research import PROCESSED_PATH, load_processed
from src.data.universe import RESEARCH_TICKERS
from src.features.market_board import CAFEF_PRICE_MULTIPLIER, hose_price_bounds_vnd, round_to_hose_tick
from src.market_data.cache import DEFAULT_MARKET_CACHE_DB, MarketDataCache
from src.market_data.clients import MarketClientError, RESTMarketDataClient, StreamingMarketDataClient
from src.market_data.normalizer import MarketDataNormalizer
from src.market_data.schedule import HOSESessionState, get_hose_session_state


class MarketDataProvider:
    """High-level coordinator keeping Research Data read-only and Trading Market Data isolated."""

    def __init__(
        self,
        *,
        rest_client: RESTMarketDataClient | None = None,
        stream_client: StreamingMarketDataClient | None = None,
        normalizer: MarketDataNormalizer | None = None,
        cache: MarketDataCache | None = None,
        research_path: str | Path = PROCESSED_PATH,
    ):
        self.normalizer = normalizer or MarketDataNormalizer(RESEARCH_TICKERS)
        self.cache = cache or MarketDataCache(DEFAULT_MARKET_CACHE_DB)
        self.rest_client = rest_client or RESTMarketDataClient(normalizer=self.normalizer)
        self.stream_client = stream_client or StreamingMarketDataClient(normalizer=self.normalizer)
        self.research_path = Path(research_path)

    def get_session_state(
        self,
        now: datetime | None = None,
        *,
        market_halted: bool = False,
    ) -> HOSESessionState:
        return get_hose_session_state(now, market_halted=market_halted)

    def load_research_data(self) -> pd.DataFrame:
        """Read-only accessor for the untouched 43-ticker Research Data stream (cached for default path)."""
        if self.research_path.resolve() == PROCESSED_PATH.resolve():
            from src.data.cache import load_processed_cached

            return load_processed_cached(self.research_path)
        return load_processed(self.research_path)

    def seed_trading_cache_from_research(
        self,
        *,
        market_mode: str = "REAL_MARKET_DATA",
        price_multiplier: float = CAFEF_PRICE_MULTIPLIER,
        overwrite_existing: bool = False,
    ) -> int:
        """Populate Trading Market Cache from read-only Research historical rows (never writes back).

        All seeded quotes are explicitly marked `HISTORICAL` (in REAL_MARKET_DATA) or seeded
        for `SIMULATED_MARKET`, never falsely labeled `REAL_TIME`.
        """
        raw = self.load_research_data()
        if raw.empty:
            return 0
        raw = raw.sort_values(["Ticker", "Date"], kind="stable")

        quotes_to_write: list[dict[str, Any]] = []
        bars_rows: list[dict[str, Any]] = []
        existing_quotes = {}
        if not overwrite_existing:
            existing_df = self.cache.list_quotes(market_mode=market_mode)
            for _, row in existing_df.iterrows():
                if row["is_supported"]:
                    existing_quotes[str(row["ticker"])] = True

        source_label = (
            "Research Historical Reference (CafeF)"
            if market_mode == "REAL_MARKET_DATA"
            else "Simulated Market Seed (from HOSE Historical)"
        )
        for ticker, grp in raw.groupby("Ticker", sort=True):
            sym = str(ticker).strip().upper()
            tail = grp.tail(120).copy()
            if tail.empty:
                continue
            last = tail.iloc[-1]
            prev = tail.iloc[-2] if len(tail) > 1 else last
            ref_vnd = float(prev["Close"]) * price_multiplier
            close_vnd = float(last["Close"]) * price_multiplier
            open_vnd = float(last["Open"]) * price_multiplier
            high_vnd = float(last["High"]) * price_multiplier
            low_vnd = float(last["Low"]) * price_multiplier
            vol = float(last["Volume"]) if pd.notna(last["Volume"]) else 0.0

            if overwrite_existing or sym not in existing_quotes:
                quotes_to_write.append(
                    self.normalizer.normalize_quote(
                        {
                            "ticker": sym,
                            "open_price": open_vnd,
                            "high_price": high_vnd,
                            "low_price": low_vnd,
                            "close_price": close_vnd,
                            "last_price": close_vnd,
                            "ref_price": ref_vnd,
                            "volume": vol,
                            "updated_at_utc": pd.Timestamp(last["Date"]).isoformat(),
                        },
                        source=source_label,
                        data_status="HISTORICAL",
                        is_live_verified=False,
                        market_mode=market_mode,
                    )
                )
            for r in tail.itertuples(index=False):
                bars_rows.append(
                    {
                        "Date": r.Date,
                        "Ticker": sym,
                        "Open": float(r.Open) * price_multiplier,
                        "High": float(r.High) * price_multiplier,
                        "Low": float(r.Low) * price_multiplier,
                        "Close": float(r.Close) * price_multiplier,
                        "Volume": float(r.Volume) if pd.notna(r.Volume) else 0.0,
                        "DataStatus": "HISTORICAL",
                        "Source": source_label,
                    }
                )

        written = self.cache.upsert_quotes(quotes_to_write)
        if bars_rows and overwrite_existing or (bars_rows and not existing_quotes):
            self.cache.append_bars(pd.DataFrame(bars_rows), market_mode=market_mode)
        return written

    def sync_ticker_from_rest(
        self,
        ticker: str,
        *,
        date_from: str | None = None,
        date_to: str | None = None,
        resolution: str | None = None,
        lookback_days: int = 3,
        replace_bars: bool = False,
    ) -> dict[str, Any]:
        """Sync one ticker from REST API into Trading Market Cache; logs failures safely."""
        sym = str(ticker).strip().upper()
        try:
            quote = self.rest_client.fetch_quote(sym)
            self.cache.upsert_quotes([quote])
            if resolution:
                bars, _ = self.rest_client.fetch_intraday_ohlcv(
                    sym,
                    resolution=resolution,
                    lookback_days=lookback_days,
                )
                if not bars.empty:
                    if replace_bars:
                        self.cache.replace_bars_for_ticker(sym, bars, market_mode="REAL_MARKET_DATA")
                    else:
                        self.cache.append_bars(bars, market_mode="REAL_MARKET_DATA")
            elif date_from and date_to:
                bars, _ = self.rest_client.fetch_historical_ohlcv(sym, date_from, date_to)
                self.cache.append_bars(bars, market_mode="REAL_MARKET_DATA")
            self.cache.log_sync(
                provider=self.rest_client.config.provider if self.rest_client.config else "unconfigured",
                transport="REST",
                market_mode="REAL_MARKET_DATA",
                status=quote["data_status"],
                message=f"Đồng bộ {sym}: {quote['data_status']} ({quote['source']})",
            )
            return quote
        except MarketClientError as exc:
            self.cache.log_sync(
                provider=self.rest_client.config.provider if self.rest_client.config else "unconfigured",
                transport="REST",
                market_mode="REAL_MARKET_DATA",
                status="ERROR",
                message=f"Lỗi đồng bộ {sym}: {exc}",
                secrets_to_mask=self.rest_client._secret_values(),
            )
            raise

    def sync_board_from_rest(self, tickers: Iterable[str] | None = None) -> int:
        """Batch-sync live quotes for the full HOSE watchlist in one fast brokerage API request."""
        targets = list(tickers) if tickers is not None else self.active_universe_tickers()
        prov_name = self.rest_client.config.provider if self.rest_client.config else "unconfigured"
        try:
            quotes = self.rest_client.fetch_quotes_batch(targets)
            written = self.cache.upsert_quotes(quotes)
            src = quotes[0]["source"] if quotes else prov_name
            self.cache.log_sync(
                provider=prov_name,
                transport="REST_BATCH",
                market_mode="REAL_MARKET_DATA",
                status="REAL_TIME" if written > 0 else "UNAVAILABLE",
                message=f"Đồng bộ bảng giá {written}/{len(targets)} mã HOSE ({src})",
            )
            return written
        except MarketClientError as exc:
            self.cache.log_sync(
                provider=prov_name,
                transport="REST_BATCH",
                market_mode="REAL_MARKET_DATA",
                status="ERROR",
                message=f"Lỗi đồng bộ bảng giá: {exc}",
                secrets_to_mask=self.rest_client._secret_values(),
            )
            raise

    def flush_stream_ticks(self) -> int:
        """Persist buffered WebSocket ticks into REAL_MARKET_DATA cache."""
        ticks = self.stream_client.drain_ticks()
        if not ticks:
            return 0
        count = self.cache.upsert_quotes(ticks)
        bars = pd.DataFrame(
            [
                {
                    "Date": t["updated_at_utc"],
                    "Ticker": t["ticker"],
                    "Open": t["open_price"] or t["last_price"],
                    "High": t["high_price"] or t["last_price"],
                    "Low": t["low_price"] or t["last_price"],
                    "Close": t["last_price"],
                    "Volume": t["volume"],
                    "DataStatus": t["data_status"],
                    "Source": t["source"],
                }
                for t in ticks
                if t.get("is_supported") and t.get("last_price")
            ]
        )
        if not bars.empty:
            self.cache.append_bars(bars, market_mode="REAL_MARKET_DATA")
        return count

    def step_simulated_market(
        self,
        *,
        tickers: Iterable[str] | None = None,
        seed: int | None = None,
        volatility: float = 0.0045,
    ) -> int:
        """Advance SIMULATED_MARKET quotes & bars explicitly (never labeled REAL MARKET DATA)."""
        board = self.cache.list_quotes(market_mode="SIMULATED_MARKET")
        if board.empty or not board["is_supported"].any():
            self.seed_trading_cache_from_research(market_mode="SIMULATED_MARKET", overwrite_existing=True)
            board = self.cache.list_quotes(market_mode="SIMULATED_MARKET")

        target_set = {str(t).strip().upper() for t in tickers} if tickers else None
        rng = np.random.default_rng(seed)
        now = datetime.now(timezone.utc)
        now_iso = now.isoformat()
        updated_quotes: list[dict[str, Any]] = []
        bar_rows: list[dict[str, Any]] = []

        for _, row in board.iterrows():
            if not row["is_supported"]:
                continue
            sym = str(row["ticker"])
            if target_set is not None and sym not in target_set:
                continue
            last_px = float(row["last_price"] or row["close_price"] or 0.0)
            ref_px = float(row["ref_price"] or last_px)
            if last_px <= 0 or ref_px <= 0:
                continue
            floor_px, ceil_px = hose_price_bounds_vnd(ref_px)
            move = float(np.clip(rng.normal(0.0, volatility), -0.02, 0.02))
            next_px = round_to_hose_tick(max(floor_px, min(ceil_px, last_px * (1.0 + move))))
            high_px = max(float(row["high_price"] or next_px), next_px)
            low_px = min(float(row["low_price"] or next_px), next_px)
            add_vol = float(rng.integers(5_000, 45_000))
            new_vol = float(row["volume"] or 0.0) + add_vol

            updated_quotes.append(
                self.normalizer.normalize_quote(
                    {
                        "ticker": sym,
                        "open_price": float(row["open_price"] or last_px),
                        "high_price": high_px,
                        "low_price": low_px,
                        "close_price": next_px,
                        "last_price": next_px,
                        "ref_price": ref_px,
                        "ceiling_price": ceil_px,
                        "floor_price": floor_px,
                        "volume": new_vol,
                        "updated_at_utc": now_iso,
                    },
                    source="SIMULATED MARKET Engine",
                    data_status="HISTORICAL",
                    is_live_verified=False,
                    market_mode="SIMULATED_MARKET",
                )
            )
            bar_rows.append(
                {
                    "Date": now,
                    "Ticker": sym,
                    "Open": last_px,
                    "High": max(last_px, next_px),
                    "Low": min(last_px, next_px),
                    "Close": next_px,
                    "Volume": add_vol,
                    "DataStatus": "HISTORICAL",
                    "Source": "SIMULATED MARKET Engine",
                }
            )

        count = self.cache.upsert_quotes(updated_quotes)
        if bar_rows:
            self.cache.append_bars(pd.DataFrame(bar_rows), market_mode="SIMULATED_MARKET")
        return count

    def active_universe_tickers(self) -> list[str]:
        """Return RESEARCH_TICKERS union any validated tickers added via Staging."""
        if self.research_path.resolve() == PROCESSED_PATH.resolve():
            from src.data.cache import get_active_universe_tickers_cached

            cached = get_active_universe_tickers_cached(self.research_path)
            if cached:
                return sorted(set(RESEARCH_TICKERS) | set(cached))
        raw = self.load_research_data()
        if raw.empty or "Ticker" not in raw.columns:
            return list(RESEARCH_TICKERS)
        present = set(raw["Ticker"].dropna().astype(str).str.strip().str.upper().unique())
        return sorted(set(RESEARCH_TICKERS) | present)

    def get_market_board(self, *, market_mode: str = "REAL_MARKET_DATA") -> pd.DataFrame:
        """Return normalized Trading Market board across active HOSE + staged tickers."""
        universe = self.active_universe_tickers()
        board = self.cache.list_quotes(market_mode=market_mode, ensure_universe=universe)
        missing_syms = set(board.loc[~board["is_supported"], "ticker"].astype(str))
        if not board["is_supported"].any():
            self.seed_trading_cache_from_research(market_mode=market_mode)
            board = self.cache.list_quotes(market_mode=market_mode, ensure_universe=universe)
        elif missing_syms:
            raw = self.load_research_data()
            if not raw.empty and "Ticker" in raw.columns:
                raw_syms = set(raw["Ticker"].dropna().astype(str).str.strip().str.upper().unique())
                if missing_syms & raw_syms:
                    self.seed_trading_cache_from_research(market_mode=market_mode, overwrite_existing=False)
                    board = self.cache.list_quotes(market_mode=market_mode, ensure_universe=universe)
        return board

    def get_valid_settlement_price(
        self,
        ticker: str,
        *,
        market_mode: str = "REAL_MARKET_DATA",
        min_timestamp_utc: str | None = None,
    ) -> tuple[float | None, str | None, str]:
        """Return valid (price, updated_at_utc, data_status) for settlement, or (None, None, 'UNAVAILABLE').

        Used by SettlementService to avoid settling with missing/disconnected/stale pre-order prices.
        """
        q = self.cache.get_quote(ticker, market_mode=market_mode)
        if q is None or not q.get("is_supported"):
            return None, None, "UNAVAILABLE"
        px = q.get("last_price")
        if px is None or float(px) <= 0:
            return None, None, "UNAVAILABLE"
        upd = str(q.get("updated_at_utc") or "")
        if min_timestamp_utc and upd:
            try:
                if pd.Timestamp(upd) < pd.Timestamp(min_timestamp_utc):
                    return None, upd, "STALE_WAITING_DATA"
            except Exception:
                return None, None, "UNAVAILABLE"
        return float(px), upd, str(q.get("data_status") or "HISTORICAL")
