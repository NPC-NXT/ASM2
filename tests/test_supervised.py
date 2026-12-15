import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.models import supervised
from src.models.supervised import NUMERIC, _time_split, make_supervised_frame, predict_new_rows, run_experiments


def _synthetic_panel(n_days: int = 80) -> pd.DataFrame:
    dates = pd.bdate_range("2024-01-01", periods=n_days)
    rng = np.random.default_rng(42)
    rows = []
    for ticker, base in [("AAA", 20.0), ("BBB", 50.0), ("CCC", 35.0)]:
        close = base
        for i, date in enumerate(dates):
            close = max(1.0, close * (1.0 + 0.001 + rng.normal(0, 0.012)))
            rows.append({
                "Date": date,
                "Ticker": ticker,
                "Open": close * 0.995,
                "High": close * 1.015,
                "Low": close * 0.985,
                "Close": close,
                "Volume": float(1000 + i * 10 + rng.integers(0, 200)),
            })
    return pd.DataFrame(rows)


class SupervisedFeatureTests(unittest.TestCase):
    def test_next_session_target_is_shifted_within_ticker(self):
        dates = pd.bdate_range("2024-01-01", periods=45)
        rows = []
        for ticker, base in [("AAA", 20), ("BBB", 50)]:
            for i, date in enumerate(dates):
                close = base + i * 0.1
                rows.append({
                    "Date": date, "Ticker": ticker,
                    "Open": close, "High": close + 1, "Low": close - 1,
                    "Close": close, "Volume": 1000 + i,
                })
        frame = make_supervised_frame(pd.DataFrame(rows))
        aaa = frame[frame.Ticker.eq("AAA")].sort_values("Date")
        self.assertAlmostEqual(aaa.iloc[0].Target_Next_Close, aaa.iloc[0].Close + 0.1)
        self.assertTrue((frame.Target_Next_Date > frame.Date).all())
        self.assertTrue(set(NUMERIC).issubset(frame.columns))

    def test_latest_unlabeled_row_can_be_featured_for_forecast(self):
        dates = pd.bdate_range("2024-01-01", periods=45)
        rows = []
        for i, date in enumerate(dates):
            close = 20 + i * 0.1
            rows.append({
                "Date": date, "Ticker": "AAA",
                "Open": close, "High": close + 1, "Low": close - 1,
                "Close": close, "Volume": 1000 + i,
            })
        frame = make_supervised_frame(pd.DataFrame(rows), require_target=False)
        self.assertEqual(frame.Date.max(), dates[-1])
        self.assertTrue(frame[NUMERIC].notna().all().all())

    def test_regression_target_is_next_session_return_and_price_is_available(self):
        dates = pd.bdate_range("2024-01-01", periods=45)
        rows = []
        for i, date in enumerate(dates):
            close = 20 + i * 0.1
            rows.append({
                "Date": date, "Ticker": "AAA",
                "Open": close, "High": close + 1, "Low": close - 1,
                "Close": close, "Volume": 1000 + i,
            })
        frame = make_supervised_frame(pd.DataFrame(rows))
        row = frame.iloc[0]
        self.assertAlmostEqual(row.Target_Next_Return, row.Target_Next_Close / row.Close - 1)
        self.assertIn("Close_Log", NUMERIC)
        self.assertIn("RSI_14", NUMERIC)

    def test_time_split_does_not_allow_training_target_to_cross_cutoff(self):
        dates = pd.bdate_range("2024-01-01", periods=60)
        rows = []
        for i, date in enumerate(dates):
            close = 20 + i * 0.1
            rows.append({
                "Date": date, "Ticker": "AAA",
                "Open": close, "High": close + 1, "Low": close - 1,
                "Close": close, "Volume": 1000 + i,
            })
        frame = make_supervised_frame(pd.DataFrame(rows))
        train, test, cutoff = _time_split(frame)
        self.assertTrue((pd.to_datetime(train.Target_Next_Date) < cutoff).all())
        self.assertTrue((pd.to_datetime(test.Target_Next_Date) >= cutoff).all())

    def test_run_experiments_exposes_metadata_and_models(self):
        panel = _synthetic_panel(80)
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(supervised, "MODEL_DIR", Path(tmp)):
                reg = run_experiments(panel, "regression", tune=False)
                self.assertIn("test_start", reg["metadata"])
                self.assertIn("test_start_target_date", reg["metadata"])
                self.assertIn("Ridge Regression", set(reg["metrics"]["Model"]))
                self.assertIn("HistGradientBoosting", set(reg["metrics"]["Model"]))
                fc_reg = predict_new_rows(panel, "regression", ticker="AAA")
                self.assertFalse(fc_reg.empty)
                self.assertTrue((fc_reg["Ticker"] == "AAA").all())

                clf = run_experiments(panel, "classification", tune=False)
                self.assertIn("Test_Brier", clf["metrics"].columns)
                self.assertIn("HistGradientBoosting", set(clf["metrics"]["Model"]))
                fc_clf = predict_new_rows(panel, "classification", ticker="BBB")
                self.assertIn("Probability_Up", fc_clf.columns)

    def test_predict_new_rows_works_when_knn_classifier_is_best_model(self):
        panel = _synthetic_panel(60)
        frame = make_supervised_frame(panel)
        knn_pipe = Pipeline([
            ("prep", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())])),
            ("model", KNeighborsClassifier(n_neighbors=5)),
        ])
        knn_pipe.fit(frame[NUMERIC], frame["Target_Direction"])
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            joblib.dump(knn_pipe, tmp_dir / "classification_best.joblib")
            with patch.object(supervised, "MODEL_DIR", tmp_dir):
                out = predict_new_rows(panel, "classification", ticker="AAA")
                self.assertFalse(out.empty)
                self.assertIn("Probability_Up", out.columns)
                self.assertTrue(out["Probability_Up"].between(0, 1).all())

    def test_fast_mode_and_win_loss_summary_percentages(self):
        panel = _synthetic_panel(80)
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(supervised, "MODEL_DIR", Path(tmp)):
                res = run_experiments(panel, "classification", tune=False, calibrate=True, fast_mode=True)
                self.assertIn("win_loss", res)
                wl = res["win_loss"]
                self.assertTrue(wl["has_data"])
                self.assertAlmostEqual(wl["win_rate_pct"] + wl["loss_rate_pct"], 100.0, places=1)
                self.assertGreaterEqual(len(wl["model_breakdown"]), 4)
                self.assertIn("training_seconds", res["metadata"])

                reg_res = run_experiments(panel, "regression", tune=False, fast_mode=True)
                self.assertTrue(reg_res["win_loss"]["has_data"])
                self.assertAlmostEqual(
                    reg_res["win_loss"]["win_rate_pct"] + reg_res["win_loss"]["loss_rate_pct"],
                    100.0,
                    places=1,
                )


if __name__ == "__main__":
    unittest.main()
