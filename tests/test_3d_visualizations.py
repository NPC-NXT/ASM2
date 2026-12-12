"""Unit tests for the 4 WebGL 3D visualizations in src/visualization/charts_3d.py."""
from __future__ import annotations

import unittest
import numpy as np
import pandas as pd

from src.models.clustering import PRICE_FEATURES
from src.visualization.charts_3d import (
    build_3d_backtest_landscape,
    build_3d_cluster_galaxy,
    build_3d_market_towers,
    build_3d_volatility_surface,
    prepare_volatility_surface_matrix,
)


class Charts3DTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.features = pd.DataFrame([
            {
                "Ticker": f"T{i:02d}",
                "Daily_Return_Std_Conditional": 0.015 + 0.002 * i,
                "Rolling_Volatility_20D_Median_Conditional": 0.014 + 0.0018 * i,
                "Rolling_Volatility_20D_P95_Conditional": 0.03 + 0.003 * i,
                "Maximum_Drawdown_Close_Conditional": -0.10 - 0.02 * i,
                "Volume_CV_Descriptive": 0.5 + 0.1 * i,
            }
            for i in range(10)
        ])
        self.labels = pd.DataFrame({
            "Ticker": self.features["Ticker"],
            "Cluster": [0 if i < 5 else 1 for i in range(10)],
        })
        dates = pd.bdate_range("2024-01-01", periods=90)
        rows = []
        for t in ["AAA", "BBB", "CCC"]:
            close = 30.0
            for d in dates:
                close = max(1.0, close * (1.0 + rng.normal(0.0, 0.02)))
                rows.append({"Date": d, "Ticker": t, "Close": close})
        self.raw = pd.DataFrame(rows)

    def test_build_3d_market_towers(self):
        fig = build_3d_market_towers(self.features, prob_map={"T00": 0.65, "T01": 0.42})
        self.assertGreaterEqual(len(fig.data), 2)
        self.assertEqual(fig.data[0].type, "mesh3d")
        self.assertEqual(fig.data[1].type, "scatter3d")

    def test_build_3d_volatility_surface(self):
        mat = prepare_volatility_surface_matrix(self.raw, top_n=3)
        self.assertFalse(mat.empty)
        fig = build_3d_volatility_surface(mat)
        self.assertEqual(len(fig.data), 1)
        self.assertEqual(fig.data[0].type, "surface")

    def test_build_3d_cluster_galaxy(self):
        fig, explained = build_3d_cluster_galaxy(
            self.features,
            self.labels,
            PRICE_FEATURES,
            scaler_name="StandardScaler",
            highlight_ticker="T00",
        )
        self.assertEqual(len(explained), 3)
        self.assertGreater(sum(explained), 0.5)
        trace_types = {trace.type for trace in fig.data}
        self.assertIn("mesh3d", trace_types)
        self.assertIn("scatter3d", trace_types)

    def test_build_3d_backtest_landscape(self):
        dates = pd.bdate_range("2025-01-01", periods=10)
        bt = pd.DataFrame([
            {
                "Date": d,
                "Ticker": t,
                "Probability_Up": 0.52 + 0.05 * (i % 4),
                "Target_Next_Return": 0.01 if (i % 2 == 0) else -0.006,
            }
            for i, d in enumerate(dates)
            for t in ["AAA", "BBB"]
        ])
        fig, grid = build_3d_backtest_landscape(
            bt,
            thresholds=(0.50, 0.56, 0.62),
            max_positions=(0.10, 0.20),
        )
        self.assertEqual(len(grid), 6)
        self.assertEqual(fig.data[0].type, "surface")


if __name__ == "__main__":
    unittest.main()
