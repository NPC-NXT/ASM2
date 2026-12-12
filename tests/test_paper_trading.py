import tempfile
import unittest
from pathlib import Path
import pandas as pd

from src.trading.paper import (
    append_paper_journal,
    backtest_direction_signals,
    load_paper_journal,
)


class PaperTradingTests(unittest.TestCase):
    def test_backtest_deducts_costs_and_reports_drawdown(self):
        frame = pd.DataFrame({
            "Date": pd.to_datetime(["2024-01-01", "2024-01-01", "2024-01-02", "2024-01-02"]),
            "Ticker": ["AAA", "BBB", "AAA", "BBB"],
            "Probability_Up": [0.8, 0.2, 0.9, 0.1],
            "Target_Next_Return": [0.05, -0.02, -0.04, 0.01],
        })
        daily, metrics = backtest_direction_signals(frame, threshold=0.6, fee_bps=10, slippage_bps=5)
        self.assertEqual(len(daily), 2)
        self.assertIn("max_drawdown", metrics)
        self.assertIn("benchmark_return", metrics)
        self.assertIn("sharpe_ratio", metrics)
        self.assertIn("Benchmark_Equity", daily.columns)
        self.assertTrue((daily["Trading_Cost"] >= 0).all())

    def test_sell_tax_applies_only_on_position_reduction(self):
        frame = pd.DataFrame({
            "Date": pd.to_datetime(["2024-01-01", "2024-01-02"]),
            "Ticker": ["AAA", "AAA"],
            "Probability_Up": [0.8, 0.2],
            "Target_Next_Return": [0.02, 0.01],
        })
        daily_no_tax, _ = backtest_direction_signals(
            frame, threshold=0.6, fee_bps=0, slippage_bps=0, sell_tax_bps=0
        )
        daily_with_tax, _ = backtest_direction_signals(
            frame, threshold=0.6, fee_bps=0, slippage_bps=0, sell_tax_bps=10
        )
        # Day 1 is a buy (no sell tax); Day 2 exits the position (sell tax applies).
        self.assertAlmostEqual(daily_no_tax.iloc[0]["Trading_Cost"], 0.0)
        self.assertAlmostEqual(daily_with_tax.iloc[0]["Trading_Cost"], 0.0)
        self.assertGreater(daily_with_tax.iloc[1]["Trading_Cost"], 0.0)

    def test_paper_journal_is_idempotent_by_date_ticker_and_sanitizes_formula(self):
        data = pd.DataFrame({
            "Date": pd.to_datetime(["2024-01-01", "2024-01-01"]),
            "Ticker": ["AAA", "AAA"],
            "Signal": [1, 0],
            "Probability_Up": [0.7, 0.4],
        })
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "journal.csv"
            self.assertEqual(append_paper_journal(data.iloc[:1], path), 1)
            self.assertEqual(append_paper_journal(data, path), 1)
            saved = load_paper_journal(path)
            self.assertEqual(len(saved), 1)
            self.assertEqual(saved.iloc[0]["Signal"], 0)

            formula_row = pd.DataFrame({
                "Date": pd.to_datetime(["2024-01-02"]),
                "Ticker": ["=CMD()"],
                "Signal": [1],
                "Probability_Up": [0.8],
            })
            append_paper_journal(formula_row, path)
            saved_after = load_paper_journal(path)
            self.assertTrue(any(str(t).startswith("'=CMD") for t in saved_after["Ticker"]))


if __name__ == "__main__":
    unittest.main()
