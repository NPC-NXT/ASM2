"""Tests for SQLite AnalyticsDB, HOSE realistic backtest, and Platt calibration."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.data.database import AnalyticsDB, PaperTradingError
from src.models import supervised
from src.models.supervised import compute_calibration_curve, predict_new_rows, run_experiments
from src.trading.paper import backtest_hose_realistic


class DatabaseTests(unittest.TestCase):
    def test_virtual_deposit_increases_cash_and_return_baseline(self):
        import tempfile
        from pathlib import Path
        from src.data.database import AnalyticsDB
        with tempfile.TemporaryDirectory() as tmp:
            db = AnalyticsDB(Path(tmp) / "paper.sqlite")
            before = db.get_account()
            result = db.deposit_virtual_cash(5_000_000, "test deposit")
            after = db.get_account()
            self.assertEqual(result["amount_vnd"], 5_000_000)
            self.assertEqual(after["cash_vnd"] - before["cash_vnd"], 5_000_000)
            self.assertEqual(after["initial_cash_vnd"] - before["initial_cash_vnd"], 5_000_000)
            self.assertEqual(len(db.list_cash_movements()), 1)

    def test_model_registry_and_signal_upsert(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = AnalyticsDB(Path(tmp) / "test.db")
            metrics = pd.DataFrame([{"Model": "HistGradientBoosting", "Val_F1": 0.55, "Test_F1": 0.52}])
            run_id = db.log_model_run(
                task="classification",
                best_model="HistGradientBoosting",
                selection_metric="Val_F1",
                calibrated=True,
                train_rows=1000,
                test_rows=200,
                test_start="2025-11-20",
                best_val_score=0.55,
                best_test_score=0.52,
                metrics=metrics,
            )
            self.assertEqual(run_id, 1)
            runs = db.list_model_runs(task="classification")
            self.assertEqual(len(runs), 1)
            self.assertTrue(bool(runs.iloc[0]["calibrated"]))

            sigs = pd.DataFrame({
                "Date": pd.to_datetime(["2026-11-17", "2026-11-17"]),
                "Ticker": ["FPT", "FPT"],
                "Model": ["HistGradientBoosting", "HistGradientBoosting"],
                "Signal": [1, 0],
                "Probability_Up": [0.68, 0.44],
            })
            total = db.upsert_signals(sigs)
            self.assertEqual(total, 1)
            listed = db.list_signals()
            self.assertEqual(len(listed), 1)
            self.assertEqual(int(listed.iloc[0]["Signal"]), 0)

    def test_paper_portfolio_lot_rules_pnl_and_reset(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = AnalyticsDB(Path(tmp) / "portfolio.db")

            # Reject non-multiple of 100 HOSE lot
            with self.assertRaisesRegex(PaperTradingError, "lô 100"):
                db.place_order("FPT", "BUY", 150, 100_000.0, "2026-11-18")

            # Reject selling shares not held
            with self.assertRaisesRegex(PaperTradingError, "Không đủ cổ phiếu"):
                db.place_order("FPT", "SELL", 100, 100_000.0, "2026-11-18")

            # Valid BUY 500 FPT @ 100,000 VND (gross 50M, fee 75k)
            buy = db.place_order("FPT", "BUY", 500, 100_000.0, "2026-11-18", fee_bps=15.0, sell_tax_bps=10.0)
            self.assertAlmostEqual(buy["gross_value_vnd"], 50_000_000.0)
            self.assertAlmostEqual(buy["fee_vnd"], 75_000.0)
            self.assertAlmostEqual(buy["tax_vnd"], 0.0)

            positions, summary = db.compute_positions({"FPT": 110_000.0})
            self.assertEqual(len(positions), 1)
            self.assertEqual(int(positions.iloc[0]["Khối lượng"]), 500)
            self.assertGreater(summary["unrealized_pnl_vnd"], 4_900_000.0)

            # Valid SELL 200 FPT @ 110,000 VND (sell tax 0.1% applies)
            sell = db.place_order("FPT", "SELL", 200, 110_000.0, "2026-11-20", fee_bps=15.0, sell_tax_bps=10.0)
            self.assertAlmostEqual(sell["tax_vnd"], 22_000.0)
            positions_after, summary_after = db.compute_positions({"FPT": 110_000.0})
            self.assertEqual(int(positions_after.iloc[0]["Khối lượng"]), 300)
            self.assertGreater(summary_after["realized_pnl_vnd"], 0.0)

            # Reset account restores clean 100M cash and empties orders
            db.reset_account(100_000_000.0)
            pos_reset, sum_reset = db.compute_positions()
            self.assertTrue(pos_reset.empty)
            self.assertAlmostEqual(sum_reset["cash_vnd"], 100_000_000.0)


class HOSERealisticBacktestTests(unittest.TestCase):
    def test_hose_backtest_enforces_t_plus_2_ceiling_floor_and_lots(self):
        dates = pd.bdate_range("2025-01-01", periods=6)
        # Day 0: buy signal -> fills Open[t+1]
        # Day 1: sell signal -> BLOCKED by T+2 (only 1 session held)
        # Day 2: sell signal -> floor lock (-7%) -> BLOCKED by floor
        # Day 3: sell signal -> normal open -> FILLS SELL with 0.1% tax
        # Day 4: buy signal -> ceiling lock (+7%) -> BLOCKED by ceiling
        rows = [
            {"Date": dates[0], "Target_Next_Date": dates[1], "Ticker": "AAA", "Probability_Up": 0.80, "Close": 20.0, "Target_Next_Open": 20.0, "Target_Next_Close": 20.5, "Target_Next_Return": 0.025},
            {"Date": dates[1], "Target_Next_Date": dates[2], "Ticker": "AAA", "Probability_Up": 0.30, "Close": 20.5, "Target_Next_Open": 20.4, "Target_Next_Close": 20.2, "Target_Next_Return": -0.014},
            {"Date": dates[2], "Target_Next_Date": dates[3], "Ticker": "AAA", "Probability_Up": 0.30, "Close": 20.2, "Target_Next_Open": 18.78, "Target_Next_Close": 19.0, "Target_Next_Return": -0.059},
            {"Date": dates[3], "Target_Next_Date": dates[4], "Ticker": "AAA", "Probability_Up": 0.30, "Close": 19.0, "Target_Next_Open": 19.2, "Target_Next_Close": 19.3, "Target_Next_Return": 0.015},
            {"Date": dates[4], "Target_Next_Date": dates[5], "Ticker": "AAA", "Probability_Up": 0.85, "Close": 19.3, "Target_Next_Open": 20.66, "Target_Next_Close": 20.66, "Target_Next_Return": 0.070},
        ]
        daily, trades, metrics = backtest_hose_realistic(
            pd.DataFrame(rows),
            threshold=0.55,
            fee_bps=15.0,
            slippage_bps=0.0,
            sell_tax_bps=10.0,
            max_position=0.50,
            initial_capital=100_000_000.0,
            settlement_days=2,
            price_limit_pct=0.07,
            price_multiplier=1000.0,
        )
        self.assertEqual(len(daily), 5)
        self.assertEqual(metrics["blocked_t_plus"], 1)
        self.assertEqual(metrics["blocked_floor"], 1)
        self.assertEqual(metrics["blocked_ceiling"], 1)
        self.assertEqual(metrics["buy_trades"], 1)
        self.assertEqual(metrics["sell_trades"], 1)
        self.assertTrue((trades["Quantity"] % 100 == 0).all())
        self.assertGreater(metrics["total_tax_vnd"], 0.0)


class CalibrationTests(unittest.TestCase):
    def test_calibrated_classification_and_reliability_curve(self):
        dates = pd.bdate_range("2024-01-01", periods=90)
        rng = np.random.default_rng(7)
        rows = []
        for ticker, base in [("AAA", 25.0), ("BBB", 40.0)]:
            close = base
            for i, date in enumerate(dates):
                close = max(1.0, close * (1.0 + rng.normal(0.0005, 0.015)))
                rows.append({
                    "Date": date, "Ticker": ticker,
                    "Open": close * 0.995, "High": close * 1.01,
                    "Low": close * 0.99, "Close": close, "Volume": 1000.0 + i * 5,
                })
        panel = pd.DataFrame(rows)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            db_path = tmp_dir / "reg.db"
            with patch.object(supervised, "MODEL_DIR", tmp_dir):
                res = run_experiments(panel, "classification", tune=False, calibrate=True, log_to_db=True, db_path=db_path)
                self.assertTrue(res["metadata"]["calibrated"])
                self.assertEqual(res["metadata"]["registry_run_id"], 1)
                fc = predict_new_rows(panel, "classification", ticker="AAA")
                self.assertFalse(fc.empty)
                self.assertTrue(fc["Probability_Up"].between(0, 1).all())

                best_preds = res["predictions"].loc[res["predictions"]["Model"].eq(res["best_name"])]
                cal_df = compute_calibration_curve(best_preds["Target_Direction"], best_preds["Probability_Up"], n_bins=5)
                self.assertFalse(cal_df.empty)


if __name__ == "__main__":
    unittest.main()
