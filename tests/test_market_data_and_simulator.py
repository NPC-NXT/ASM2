"""Unit & integration tests for market data, HOSE schedule, Prediction Simulator, and ML upgrades."""
from __future__ import annotations

from datetime import date, datetime, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.data.universe import RESEARCH_TICKERS
from src.market_data import (
    HOSE_TZ,
    MarketClientError,
    MarketDataCache,
    MarketDataNormalizer,
    MarketDataProvider,
    RESTClientConfig,
    RESTMarketDataClient,
    RateLimiter,
    StreamingMarketDataClient,
    compute_prediction_expiry,
    get_hose_session_state,
)
from src.models.clustering import PRICE_FEATURES, find_cluster_peers, rank_clustering_configs, run_clustering
from src.models.supervised import build_live_forecast_board, run_experiments, walk_forward_backtest_summary
from src.models import supervised
from src.simulator import (
    AccountIsolationError,
    DoubleSettlementError,
    FutureDataError,
    InsufficientBalanceError,
    PaperAccountService,
    PredictionLockedError,
    PredictionRules,
    PredictionService,
    SettlementService,
    SimulatorStore,
    TradingHistoryRepository,
    UserAccountService,
)


def _sample_research_csv(path: Path) -> None:
    dates = pd.bdate_range("2025-01-01", periods=10)
    rows = []
    for sym in RESEARCH_TICKERS[:5]:
        px = 25.0
        for i, d in enumerate(dates):
            px += 0.2
            rows.append({
                "Date": d.strftime("%Y-%m-%d"),
                "Ticker": sym,
                "Open": px - 0.1,
                "High": px + 0.3,
                "Low": px - 0.3,
                "Close": px,
                "Volume": 10000 + i * 100,
            })
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


class MarketDataAndScheduleTests(unittest.TestCase):
    def test_rest_api_fetch_normalize_rate_limit_and_secret_redaction(self):
        calls = []

        def fake_transport(method, url, headers, body, timeout):
            calls.append((method, url))
            if url.endswith("/api/v3/auth/token"):
                return 200, {}, json.dumps({"accessToken": "tok_123"}).encode()
            if "/api/v3/data/quote" in url:
                return 200, {}, json.dumps({
                    "data": {
                        "symbol": "FPT",
                        "open": 120_000,
                        "high": 122_500,
                        "low": 119_500,
                        "close": 121_000,
                        "lastPrice": 121_500,
                        "refPrice": 120_000,
                        "volume": 2_500_000,
                        "data_status": "REAL_TIME",
                    }
                }).encode()
            return 200, {}, json.dumps({
                "data": [
                    {"symbol": "FPT", "tradingDate": "2026-03-02", "open": 120000, "high": 122000, "low": 119000, "close": 121000, "volume": 1000},
                    {"symbol": "FPT", "tradingDate": "2026-03-02", "open": 120000, "high": 122000, "low": 119000, "close": 121500, "volume": 1200},
                    {"symbol": "FPT", "tradingDate": "2026-03-03", "open": 120000, "high": 118000, "low": 125000, "close": 121000, "volume": 500},
                ],
                "pageCount": 1,
            }).encode()

        cfg = RESTClientConfig(
            provider="ssi",
            api_key="my_super_secret_key",
            api_secret="my_super_secret_val",
            claims_realtime=False,  # unverified license must NEVER claim REAL_TIME
            min_interval_seconds=0.0,
            max_calls_per_minute=20,
        )
        client = RESTMarketDataClient(cfg, transport=fake_transport)
        with TemporaryDirectory() as tmp:
            res_csv = Path(tmp) / "processed.csv"
            _sample_research_csv(res_csv)
            raw_before = res_csv.read_text(encoding="utf-8")
            provider = MarketDataProvider(
                rest_client=client,
                cache=MarketDataCache(Path(tmp) / "market.db"),
                research_path=res_csv,
            )
            quote = provider.sync_ticker_from_rest("FPT", date_from="2026-03-01", date_to="2026-03-05")
            # Must honestly downgrade claimed REAL_TIME to DELAYED when license is unverified
            self.assertEqual(quote["data_status"], "DELAYED")
            self.assertEqual(quote["last_price"], 121_500.0)
            self.assertGreater(quote["ceiling_price"], quote["ref_price"])
            self.assertLess(quote["floor_price"], quote["ref_price"])

            bars = provider.cache.get_bars("FPT", market_mode="REAL_MARKET_DATA")
            # Duplicate resolved to newest (121500) & invalid OHLC row (High < Low) dropped
            self.assertEqual(len(bars), 1)
            self.assertEqual(float(bars.iloc[0]["Close"]), 121_500.0)

            # Unsupported ticker shows UNAVAILABLE instead of fabricating prices
            board = provider.get_market_board(market_mode="REAL_MARKET_DATA")
            self.assertEqual(len(board), 43)
            missing_row = board[board["ticker"].eq("ZZZ")]
            self.assertTrue(missing_row.empty)
            unavail = provider.normalizer.unavailable_quote("KDH")
            self.assertEqual(unavail["data_status"], "UNAVAILABLE")
            self.assertIsNone(unavail["last_price"])

            # Research CSV must remain byte-for-byte untouched
            self.assertEqual(res_csv.read_text(encoding="utf-8"), raw_before)

    def test_rate_limiter_and_log_redaction(self):
        limiter = RateLimiter(max_calls_per_minute=2, min_interval_seconds=0.0)
        limiter.acquire(now=100.0)
        limiter.acquire(now=100.5)
        with self.assertRaises(MarketClientError):
            limiter.acquire(now=101.0)

        with TemporaryDirectory() as tmp:
            cache = MarketDataCache(Path(tmp) / "market.db")
            cache.log_sync(
                provider="ssi",
                transport="REST",
                market_mode="REAL_MARKET_DATA",
                status="ERROR",
                message="Auth failed using secret_abc_999",
                secrets_to_mask=("secret_abc_999",),
            )
            logs = cache.list_logs()
            self.assertIn("***REDACTED***", logs.iloc[0]["message"])
            self.assertNotIn("secret_abc_999", logs.iloc[0]["message"])

    def test_streaming_client_and_simulated_market_isolation(self):
        stream = StreamingMarketDataClient(claims_realtime=False)
        self.assertEqual(stream.connect(token_or_key=""), "DISCONNECTED")
        tick = stream.ingest_tick({"ticker": "VNM", "last_price": 68_500, "ref_price": 68_000, "volume": 10000})
        self.assertEqual(tick["data_status"], "DELAYED")
        self.assertEqual(stream.status, "CONNECTED")

        with TemporaryDirectory() as tmp:
            res_csv = Path(tmp) / "processed.csv"
            _sample_research_csv(res_csv)
            provider = MarketDataProvider(
                stream_client=stream,
                cache=MarketDataCache(Path(tmp) / "market.db"),
                research_path=res_csv,
            )
            flushed = provider.flush_stream_ticks()
            self.assertEqual(flushed, 1)

            # SIMULATED_MARKET updates must NEVER overwrite REAL_MARKET_DATA quotes
            provider.step_simulated_market(tickers=["ANV"], seed=123)
            real_q = provider.cache.get_quote("VNM", market_mode="REAL_MARKET_DATA")
            sim_q = provider.cache.get_quote("ANV", market_mode="SIMULATED_MARKET")
            self.assertEqual(real_q["last_price"], 68_500.0)
            self.assertEqual(sim_q["market_mode"], "SIMULATED_MARKET")
            self.assertNotEqual(sim_q["data_status"], "REAL_TIME")

    def test_hose_schedule_sessions_holidays_and_eod(self):
        # Mon 2026-03-02 10:00 VN -> MORNING_CONTINUOUS
        open_dt = datetime(2026, 3, 2, 10, 0, tzinfo=HOSE_TZ)
        st_open = get_hose_session_state(open_dt)
        self.assertTrue(st_open.is_open)
        self.assertEqual(st_open.code, "MORNING_CONTINUOUS")
        exp, _ = compute_prediction_expiry("EOD", now=open_dt, market_mode="REAL_MARKET_DATA")
        self.assertEqual(exp.astimezone(HOSE_TZ).hour, 14)
        self.assertEqual(exp.astimezone(HOSE_TZ).minute, 45)

        # Lunch break 12:00 VN
        lunch = get_hose_session_state(datetime(2026, 3, 2, 12, 0, tzinfo=HOSE_TZ))
        self.assertFalse(lunch.is_open)
        self.assertEqual(lunch.code, "LUNCH_BREAK")

        # After hours 15:10 VN -> EOD rejected in REAL_MARKET_DATA
        after_dt = datetime(2026, 3, 2, 15, 10, tzinfo=HOSE_TZ)
        self.assertEqual(get_hose_session_state(after_dt).code, "AFTER_HOURS")
        with self.assertRaises(ValueError):
            compute_prediction_expiry("EOD", now=after_dt, market_mode="REAL_MARKET_DATA")

        # Holiday (2026-09-02) & Weekend & Halted
        self.assertEqual(get_hose_session_state(datetime(2026, 9, 2, 10, 0, tzinfo=HOSE_TZ)).code, "HOLIDAY")
        self.assertEqual(get_hose_session_state(datetime(2026, 3, 7, 10, 0, tzinfo=HOSE_TZ)).code, "WEEKEND")
        self.assertEqual(get_hose_session_state(open_dt, market_halted=True).code, "HALTED")


class PredictionSimulatorTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.store = SimulatorStore(Path(self.tmp.name) / "sim.db")
        self.users = UserAccountService(self.store)
        self.accounts = PaperAccountService(self.store)
        self.rules = PredictionRules(reward_rate=0.80, draw_threshold_pct=0.0, min_stake_usd=10.0, max_stake_usd=20_000.0)
        self.preds = PredictionService(self.store, rules=self.rules)
        self.settle = SettlementService(self.store)
        self.history = TradingHistoryRepository(self.store)

        self.users.ensure_user("u_alice", full_name="Alice Trader")
        self.users.ensure_user("u_bob", full_name="Bob Trader")

    def tearDown(self):
        self.tmp.cleanup()

    def test_place_win_loss_draw_immutability_and_no_double_settlement(self):
        t0 = datetime(2026, 3, 2, 3, 0, tzinfo=timezone.utc)
        t1 = datetime(2026, 3, 2, 3, 5, tzinfo=timezone.utc)

        # Future price timestamp must be rejected
        with self.assertRaises(FutureDataError):
            self.preds.place_prediction(
                user_id="u_alice",
                ticker="FPT",
                direction="UP",
                horizon_code="5m",
                stake_usd=100.0,
                entry_price=120_000.0,
                entry_time_utc=t0,
                expires_at_utc=t1,
                data_timestamp_utc=datetime(2026, 3, 2, 3, 10, tzinfo=timezone.utc),
            )

        # Place valid UP prediction (stake=100, reward=80%)
        p_win = self.preds.place_prediction(
            user_id="u_alice",
            ticker="FPT",
            direction="UP",
            horizon_code="5m",
            stake_usd=100.0,
            entry_price=120_000.0,
            entry_time_utc=t0,
            expires_at_utc=t1,
            data_timestamp_utc=t0,
        )
        # Cash immediately reserved -> 9,900
        self.assertAlmostEqual(self.accounts.get_account("u_alice")["cash_balance_usd"], 9_900.0)

        # Confirmed prediction cannot be edited
        with self.assertRaises(PredictionLockedError):
            self.preds.modify_prediction(p_win["prediction_id"], user_id="u_alice", stake_usd=500.0)

        # Settle WIN (+100 + 80 = 180 payout -> cash = 10,080)
        res_win = self.settle.settle_prediction(
            p_win["prediction_id"],
            user_id="u_alice",
            settlement_price=121_000.0,
            settlement_time_utc=t1,
            settlement_status="DELAYED",
        )
        self.assertEqual(res_win["status"], "WIN")
        self.assertAlmostEqual(res_win["net_pnl_usd"], 80.0)
        self.assertAlmostEqual(self.accounts.get_account("u_alice")["cash_balance_usd"], 10_080.0)

        # Double settlement attempt must fail and NOT credit twice
        with self.assertRaises(DoubleSettlementError):
            self.settle.settle_prediction(
                p_win["prediction_id"],
                user_id="u_alice",
                settlement_price=125_000.0,
                settlement_time_utc=t1,
            )
        self.assertAlmostEqual(self.accounts.get_account("u_alice")["cash_balance_usd"], 10_080.0)

        # LOSS & DRAW cases
        p_loss = self.preds.place_prediction(
            user_id="u_alice", ticker="VNM", direction="UP", horizon_code="1m",
            stake_usd=50.0, entry_price=70_000.0, entry_time_utc=t0, expires_at_utc=t1,
        )
        res_loss = self.settle.settle_prediction(p_loss["prediction_id"], user_id="u_alice", settlement_price=69_000.0, settlement_time_utc=t1)
        self.assertEqual(res_loss["status"], "LOSS")
        self.assertAlmostEqual(self.accounts.get_account("u_alice")["cash_balance_usd"], 10_030.0)

        p_draw = self.preds.place_prediction(
            user_id="u_alice", ticker="HPG", direction="DOWN", horizon_code="1m",
            stake_usd=100.0, entry_price=28_000.0, entry_time_utc=t0, expires_at_utc=t1,
        )
        res_draw = self.settle.settle_prediction(p_draw["prediction_id"], user_id="u_alice", settlement_price=28_000.0, settlement_time_utc=t1)
        self.assertEqual(res_draw["status"], "DRAW")
        self.assertAlmostEqual(self.accounts.get_account("u_alice")["cash_balance_usd"], 10_030.0)

    def test_negative_balance_blocked_missing_settlement_waiting_data_topup_and_isolation(self):
        t0 = datetime(2026, 3, 2, 3, 0, tzinfo=timezone.utc)
        t1 = datetime(2026, 3, 2, 3, 5, tzinfo=timezone.utc)

        # Oversized bet must be blocked (never negative balance)
        with self.assertRaises(InsufficientBalanceError):
            self.preds.place_prediction(
                user_id="u_bob", ticker="FPT", direction="UP", horizon_code="5m",
                stake_usd=10_500.0, entry_price=120_000.0, entry_time_utc=t0, expires_at_utc=t1,
            )

        # Missing/disconnected settlement price -> WAITING_DATA (not auto win/loss)
        p_wait = self.preds.place_prediction(
            user_id="u_bob", ticker="MWG", direction="DOWN", horizon_code="5m",
            stake_usd=10_000.0, entry_price=60_000.0, entry_time_utc=t0, expires_at_utc=t1,
        )
        acct_empty = self.accounts.get_account("u_bob")
        self.assertAlmostEqual(acct_empty["cash_balance_usd"], 0.0)
        self.assertTrue(acct_empty["is_out_of_capital"])

        waiting = self.settle.settle_prediction(
            p_wait["prediction_id"],
            user_id="u_bob",
            settlement_price=None,
            settlement_time_utc=t1,
            settlement_status="UNAVAILABLE",
        )
        self.assertEqual(waiting["status"], "WAITING_DATA")
        self.assertEqual(self.accounts.get_account("u_bob")["total_predictions"], 0)

        # Strict isolation: Alice cannot read, edit, or settle Bob's prediction
        with self.assertRaises(AccountIsolationError):
            self.history.get_prediction(p_wait["prediction_id"], user_id="u_alice")
        with self.assertRaises(AccountIsolationError):
            self.preds.modify_prediction(p_wait["prediction_id"], user_id="u_alice")
        with self.assertRaises(AccountIsolationError):
            self.settle.settle_prediction(p_wait["prediction_id"], user_id="u_alice", settlement_price=59_000.0, settlement_time_utc=t1)

        # Top-up virtual capital restores cash & updates initial_capital baseline
        topped = self.accounts.top_up_virtual_capital("u_bob", 5_000.0)
        self.assertAlmostEqual(topped["cash_balance_usd"], 5_000.0)
        self.assertAlmostEqual(topped["initial_capital_usd"], 15_000.0)

        # Can recover WAITING_DATA once valid settlement price arrives
        settled = self.settle.settle_prediction(
            p_wait["prediction_id"], user_id="u_bob", settlement_price=58_000.0, settlement_time_utc=t1, settlement_status="DELAYED"
        )
        self.assertEqual(settled["status"], "WIN")
        lb = self.history.get_leaderboard()
        self.assertIn("Tỷ lệ đúng (%)", lb.columns)
        self.assertIn("Số lượt", lb.columns)
        self.assertEqual(len(lb), 2)
        daily = self.history.performance_by_period("u_bob", freq="day")
        self.assertEqual(int(daily.iloc[0]["Số lượt"]), 1)

    def test_simulated_30s_horizon_and_legacy_schema_migration(self):
        import sqlite3

        t0 = datetime(2026, 3, 2, 3, 0, tzinfo=timezone.utc)
        exp_30s, _ = compute_prediction_expiry("30s", now=t0, market_mode="SIMULATED_MARKET")
        self.assertEqual(int((exp_30s - t0).total_seconds()), 30)
        with self.assertRaises(ValueError):
            compute_prediction_expiry("30s", now=t0, market_mode="REAL_MARKET_DATA")

        # Simulate pre-existing SQLite DB with old horizon CHECK constraint ('1m','5m','15m','30m','EOD')
        with TemporaryDirectory() as mig_dir:
            legacy_db = Path(mig_dir) / "legacy_sim.db"
            conn = sqlite3.connect(str(legacy_db))
            conn.executescript(
                """
                CREATE TABLE sim_users (
                    user_id TEXT PRIMARY KEY,
                    username TEXT NOT NULL,
                    full_name TEXT NOT NULL,
                    email TEXT NOT NULL DEFAULT '',
                    account_mode TEXT NOT NULL DEFAULT 'DEMO',
                    created_at_utc TEXT NOT NULL,
                    updated_at_utc TEXT NOT NULL
                );
                CREATE TABLE sim_accounts (
                    user_id TEXT PRIMARY KEY REFERENCES sim_users(user_id) ON DELETE CASCADE,
                    initial_capital_usd REAL NOT NULL CHECK (initial_capital_usd >= 0),
                    cash_balance_usd REAL NOT NULL CHECK (cash_balance_usd >= 0),
                    total_topped_up_usd REAL NOT NULL DEFAULT 0,
                    total_won_usd REAL NOT NULL DEFAULT 0,
                    total_lost_usd REAL NOT NULL DEFAULT 0,
                    total_predictions INTEGER NOT NULL DEFAULT 0,
                    wins INTEGER NOT NULL DEFAULT 0,
                    losses INTEGER NOT NULL DEFAULT 0,
                    draws INTEGER NOT NULL DEFAULT 0,
                    created_at_utc TEXT NOT NULL,
                    updated_at_utc TEXT NOT NULL
                );
                CREATE TABLE sim_predictions (
                    prediction_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL REFERENCES sim_users(user_id) ON DELETE CASCADE,
                    ticker TEXT NOT NULL,
                    direction TEXT NOT NULL CHECK (direction IN ('UP', 'DOWN')),
                    horizon_code TEXT NOT NULL CHECK (horizon_code IN ('1m', '5m', '15m', '30m', 'EOD')),
                    market_mode TEXT NOT NULL CHECK (market_mode IN ('REAL_MARKET_DATA', 'SIMULATED_MARKET')),
                    data_status TEXT NOT NULL,
                    entry_price REAL NOT NULL CHECK (entry_price > 0),
                    entry_time_utc TEXT NOT NULL,
                    expires_at_utc TEXT NOT NULL,
                    stake_usd REAL NOT NULL CHECK (stake_usd > 0),
                    reward_rate REAL NOT NULL CHECK (reward_rate > 0),
                    draw_threshold_pct REAL NOT NULL DEFAULT 0,
                    status TEXT NOT NULL CHECK (status IN ('OPEN', 'WAITING_DATA', 'WIN', 'LOSS', 'DRAW')),
                    locked INTEGER NOT NULL DEFAULT 1 CHECK (locked = 1),
                    settlement_price REAL,
                    settlement_time_utc TEXT,
                    settlement_status TEXT,
                    payout_usd REAL,
                    net_pnl_usd REAL,
                    settled_at_utc TEXT,
                    note TEXT NOT NULL DEFAULT ''
                );
                CREATE TABLE sim_cash_ledger (
                    ledger_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL REFERENCES sim_users(user_id) ON DELETE CASCADE,
                    prediction_id INTEGER REFERENCES sim_predictions(prediction_id),
                    movement_type TEXT NOT NULL,
                    amount_usd REAL NOT NULL,
                    balance_after_usd REAL NOT NULL,
                    note TEXT NOT NULL DEFAULT '',
                    created_at_utc TEXT NOT NULL
                );
                """
            )
            conn.close()

            migrated_store = SimulatorStore(legacy_db)
            mig_users = UserAccountService(migrated_store)
            mig_preds = PredictionService(migrated_store)
            mig_users.ensure_user("u_mig", username="mig", full_name="Migrated User")
            p_fast = mig_preds.place_prediction(
                user_id="u_mig",
                ticker="FPT",
                direction="UP",
                horizon_code="30s",
                stake_usd=50.0,
                entry_price=120_000.0,
                entry_time_utc=t0,
                expires_at_utc=exp_30s,
                market_mode="SIMULATED_MARKET",
                data_status="SIMULATED",
            )
            self.assertEqual(p_fast["horizon_code"], "30s")

    def test_play_history_handles_nan_ledger_rows_and_persists_per_account_win_loss(self):
        from src.account_views import build_play_history_display_rows
        from src.currency import get_active_fx_rate

        u1 = self.users.resolve_auth_user({"user_id": 101, "username": "alice", "full_name": "Alice", "email": "alice@example.com"})
        u2 = self.users.resolve_auth_user({"user_id": 202, "username": "bob", "full_name": "Bob", "email": "bob@example.com"})
        self.assertEqual(u1["user_id"], "auth_101")
        self.assertEqual(u2["user_id"], "auth_202")

        t0 = datetime(2026, 3, 2, 3, 0, tzinfo=timezone.utc)
        t1 = datetime(2026, 3, 2, 3, 1, tzinfo=timezone.utc)
        p1 = self.preds.place_prediction(
            user_id="auth_101", ticker="FPT", direction="UP", horizon_code="30s",
            stake_usd=200.0, entry_price=50_000.0, entry_time_utc=t0, expires_at_utc=t1,
            market_mode="SIMULATED_MARKET", data_status="SIMULATED",
        )
        self.settle.settle_prediction(p1["prediction_id"], user_id="auth_101", settlement_price=51_000.0, settlement_time_utc=t1)
        p2 = self.preds.place_prediction(
            user_id="auth_202", ticker="HPG", direction="DOWN", horizon_code="1m",
            stake_usd=300.0, entry_price=28_000.0, entry_time_utc=t0, expires_at_utc=t1,
            market_mode="SIMULATED_MARKET", data_status="SIMULATED",
        )
        self.settle.settle_prediction(p2["prediction_id"], user_id="auth_202", settlement_price=29_000.0, settlement_time_utc=t1)

        # Re-open from disk with a fresh SimulatorStore to verify persistence & isolation
        reopened = SimulatorStore(self.store.db_path)
        acct_svc2 = PaperAccountService(reopened)
        hist_repo2 = TradingHistoryRepository(reopened)
        a1 = acct_svc2.get_account("auth_101")
        a2 = acct_svc2.get_account("auth_202")
        self.assertEqual(a1["wins"], 1)
        self.assertEqual(a1["losses"], 0)
        self.assertAlmostEqual(a1["win_rate_pct"], 100.0)
        self.assertEqual(a2["wins"], 0)
        self.assertEqual(a2["losses"], 1)
        self.assertAlmostEqual(a2["win_rate_pct"], 0.0)

        # Ledger contains INITIAL_GRANT where prediction_id is NULL (becomes float NaN in pandas)
        hist1 = hist_repo2.list_user_predictions("auth_101")
        ledger1 = hist_repo2.list_cash_ledger("auth_101")
        self.assertTrue(ledger1["prediction_id"].isna().any())
        rows = build_play_history_display_rows(
            hist1,
            ledger1,
            lang="vi",
            cur_code="USD",
            tz_name="Asia/Ho_Chi_Minh",
            date_fmt="DD/MM/YYYY",
            fx=get_active_fx_rate(),
        )
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["Kết quả"], "WIN")
        self.assertIn("$10,000.00", rows[0]["Số dư trước"])
        self.assertIn("$10,160.00", rows[0]["Số dư sau"])


class MLUpgradeTests(unittest.TestCase):
    def test_clustering_consensus_and_peers(self):
        rng = np.random.default_rng(7)
        rows = []
        for i in range(10):
            base = (0.01, 0.02, 0.04, -0.10) if i < 5 else (0.03, 0.06, 0.11, -0.42)
            rows.append({"Ticker": f"S{i:02d}", **dict(zip(PRICE_FEATURES, np.array(base) + rng.normal(0, 0.001, 4))), "Volume_CV_Descriptive": 0.25 + 0.02 * i})
        feats = pd.DataFrame(rows)
        run = run_clustering(feats)
        ranked = rank_clustering_configs(run.metrics, stability=run.stability)
        self.assertIn("Consensus_Score", ranked.columns)
        top = ranked.iloc[0]
        peers = find_cluster_peers(
            feats, run.labels, "S00",
            feature_set=str(top["Feature_Set"]),
            algorithm=str(top["Algorithm"]),
            scaler=str(top["Scaler"]),
            params=str(top["Parameters"]),
            top_n=3,
        )
        self.assertEqual(len(peers), 3)
        self.assertNotIn("S00", set(peers["Ticker"]))

    def test_walk_forward_summary_and_live_forecast_board(self):
        dates = pd.bdate_range("2025-01-01", periods=70)
        rng = np.random.default_rng(11)
        rows = []
        for t, px in [("AAA", 25.0), ("BBB", 40.0), ("CCC", 60.0)]:
            c = px
            for i, d in enumerate(dates):
                c = max(5.0, c * (1.0 + 0.001 + rng.normal(0, 0.01)))
                rows.append({"Date": d, "Ticker": t, "Open": c * 0.99, "High": c * 1.01, "Low": c * 0.98, "Close": c, "Volume": 1000 + i})
        panel = pd.DataFrame(rows)
        with TemporaryDirectory() as tmp:
            with patch.object(supervised, "MODEL_DIR", Path(tmp)):
                reg = run_experiments(panel, "regression", tune=False, log_to_db=False)
                clf = run_experiments(panel, "classification", tune=False, calibrate=True, log_to_db=False)
                wf_reg = walk_forward_backtest_summary(reg["predictions"], "regression", model_name=reg["best_name"])
                wf_clf = walk_forward_backtest_summary(clf["predictions"], "classification", model_name=clf["best_name"])
                self.assertFalse(wf_reg.empty)
                self.assertFalse(wf_clf.empty)
                board = build_live_forecast_board(panel)
                self.assertEqual(set(board["Ticker"]), {"AAA", "BBB", "CCC"})
                self.assertIn("Tín hiệu tổng hợp", board.columns)


if __name__ == "__main__":
    unittest.main()
