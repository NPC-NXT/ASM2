"""Unit tests for Vietnamese HOSE market board rules and technical indicators."""
from __future__ import annotations

import unittest
import numpy as np
import pandas as pd

from src.features.market_board import (
    build_market_board_snapshot,
    classify_vn_price_color,
    compute_cross_ticker_comparison,
    compute_period_risk_summary,
    compute_ticker_technicals,
    hose_price_bounds_vnd,
    hose_tick_size_vnd,
)


class MarketBoardTests(unittest.TestCase):
    def test_hose_tick_sizes_and_price_bounds(self):
        self.assertEqual(hose_tick_size_vnd(8_500), 10)
        self.assertEqual(hose_tick_size_vnd(25_000), 50)
        self.assertEqual(hose_tick_size_vnd(80_000), 100)

        floor_px, ceil_px = hose_price_bounds_vnd(20_000.0)
        self.assertEqual(floor_px % 50, 0)
        self.assertEqual(ceil_px % 50, 0)
        self.assertGreaterEqual(floor_px, 20_000.0 * 0.93 - 1e-6)
        self.assertLessEqual(ceil_px, 20_000.0 * 1.07 + 1e-6)

        self.assertEqual(classify_vn_price_color(ceil_px, 20_000.0)[0], "Trần")
        self.assertEqual(classify_vn_price_color(floor_px, 20_000.0)[0], "Sàn")
        self.assertEqual(classify_vn_price_color(20_500.0, 20_000.0)[0], "Tăng")
        self.assertEqual(classify_vn_price_color(19_500.0, 20_000.0)[0], "Giảm")
        self.assertEqual(classify_vn_price_color(20_000.0, 20_000.0)[0], "Tham chiếu")

    def test_technicals_board_snapshot_and_cross_ticker(self):
        dates = pd.bdate_range("2025-01-01", periods=60)
        rows = []
        for ticker, base in [("FPT", 100.0), ("HPG", 25.0)]:
            px = base
            for i, d in enumerate(dates):
                px = px * (1.0 + (0.004 if ticker == "FPT" else -0.001) + 0.005 * np.sin(i))
                rows.append({
                    "Date": d,
                    "Ticker": ticker,
                    "Open": px * 0.995,
                    "High": px * 1.01,
                    "Low": px * 0.99,
                    "Close": px,
                    "Volume": 1_000_000.0 + i * 1000.0,
                })
        df = pd.DataFrame(rows)

        tech = compute_ticker_technicals(df[df["Ticker"] == "FPT"])
        self.assertIn("RSI_14", tech.columns)
        self.assertIn("MACD", tech.columns)
        self.assertIn("BB_Upper", tech.columns)
        self.assertTrue(tech["RSI_14"].dropna().between(0, 100).all())

        risk = compute_period_risk_summary(tech)
        self.assertLessEqual(risk["max_drawdown_pct"], 0.0)
        self.assertGreater(risk["avg_gtgd_ty"], 0.0)

        board = build_market_board_snapshot(df)
        self.assertEqual(set(board["Mã CP"]), {"FPT", "HPG"})
        self.assertTrue((board["Sàn (-7%)"] < board["Tham chiếu"]).all())
        self.assertTrue((board["Trần (+7%)"] > board["Tham chiếu"]).all())

        norm_long, corr = compute_cross_ticker_comparison(df, ["FPT", "HPG"])
        self.assertEqual(set(norm_long["Ticker"].unique()), {"FPT", "HPG"})
        self.assertEqual(corr.shape, (2, 2))


if __name__ == "__main__":
    unittest.main()
