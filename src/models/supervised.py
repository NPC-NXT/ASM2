"""Leakage-aware supervised experiments for next-session return and direction.

The regression target is next-session return, not absolute price. Predictions are
converted back to price using the last observed close. All splits are chronological
and based on target dates to prevent a training label from crossing the holdout.
Model selection uses an internal chronological validation block inside Train to
reduce test-set selection bias, and optional Platt probability calibration is
fitted strictly on that validation block.
"""
from __future__ import annotations

import json
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from src.data.database import AnalyticsDB, DEFAULT_DB_PATH
from src.logging_utils import get_logger

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "artifacts" / "supervised"
_DEFAULT_MODEL_DIR = MODEL_DIR
logger = get_logger("hose_analytics.supervised")

NUMERIC = [
    "Close_Log", "Open_Ratio", "High_Ratio", "Low_Ratio", "Volume_Log",
    "Return_1", "Return_2", "Return_5", "Return_10",
    "MA5_Ratio", "MA20_Ratio",
    "Volatility_5", "Volatility_20", "Range_Ratio",
    "RSI_14", "BB_Position_20", "Volume_Ratio_5_20",
    "Market_Median_Return_1", "Relative_Return_1",
]
CATEGORICAL = ["Ticker"]
FEATURES = NUMERIC + CATEGORICAL


class PlattCalibratedModel:
    """Picklable post-hoc Platt (sigmoid) probability calibrator fitted on a chronological val set."""

    def __init__(self, base_estimator: Pipeline, calibrator: LogisticRegression):
        self.base_estimator = base_estimator
        self.calibrator = calibrator
        self.named_steps = getattr(base_estimator, "named_steps", {})
        if hasattr(base_estimator, "feature_names_in_"):
            self.feature_names_in_ = base_estimator.feature_names_in_

    @staticmethod
    def _to_logit(probs: np.ndarray) -> np.ndarray:
        clipped = np.clip(np.asarray(probs, dtype=float), 1e-6, 1.0 - 1e-6)
        return np.log(clipped / (1.0 - clipped)).reshape(-1, 1)

    def predict_proba(self, X) -> np.ndarray:
        raw_prob = self.base_estimator.predict_proba(X)[:, 1]
        return self.calibrator.predict_proba(self._to_logit(raw_prob))

    def predict(self, X) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def _fit_platt_calibrator(
    val_probs: np.ndarray, y_val: pd.Series
) -> LogisticRegression | None:
    if y_val.nunique() < 2 or len(y_val) < 20:
        return None
    x_logit = PlattCalibratedModel._to_logit(val_probs)
    cal = LogisticRegression(C=1.0, max_iter=500)
    cal.fit(x_logit, y_val.to_numpy(dtype=int))
    return cal


def compute_calibration_curve(
    y_true: pd.Series | np.ndarray,
    prob_up: pd.Series | np.ndarray,
    n_bins: int = 10,
) -> pd.DataFrame:
    """Compute binned reliability diagram points for binary probabilities."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(prob_up, dtype=float)
    valid = np.isfinite(p)
    y, p = y[valid], np.clip(p[valid], 0.0, 1.0)
    if len(y) < 10 or len(np.unique(y)) < 2:
        return pd.DataFrame(columns=["Bin_Pred_Mean", "Bin_True_Rate"])
    prob_true, prob_pred = calibration_curve(y, p, n_bins=n_bins, strategy="quantile")
    return pd.DataFrame({"Bin_Pred_Mean": prob_pred, "Bin_True_Rate": prob_true})


def _compute_rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0).rolling(window, min_periods=window).mean()
    loss = (-delta.clip(upper=0.0)).rolling(window, min_periods=window).mean()
    denom = gain + loss
    return np.where(denom > 0, gain / denom, 0.5)


def make_supervised_frame(raw: pd.DataFrame, require_target: bool = True) -> pd.DataFrame:
    required = {"Date", "Ticker", "Open", "High", "Low", "Close", "Volume"}
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f"Thiếu cột bắt buộc: {', '.join(sorted(missing))}")
    d = raw.copy()
    d["Date"] = pd.to_datetime(d["Date"], errors="coerce")
    d["Ticker"] = d["Ticker"].astype("string").str.strip().str.upper()
    for c in ["Open", "High", "Low", "Close", "Volume"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.dropna(subset=list(required))
    d = d[(d["Close"] > 0) & (d["Open"] > 0) & (d["High"] > 0) & (d["Low"] > 0)]
    d = d.sort_values(["Ticker", "Date"], kind="stable").drop_duplicates(
        ["Ticker", "Date"], keep="last"
    )
    g = d.groupby("Ticker", group_keys=False)
    d["Return_1"] = g["Close"].pct_change()
    d["Return_2"] = g["Close"].pct_change(2)
    d["Return_5"] = g["Close"].pct_change(5)
    d["Return_10"] = g["Close"].pct_change(10)
    d["MA5"] = g["Close"].transform(lambda s: s.rolling(5, min_periods=5).mean())
    d["MA20"] = g["Close"].transform(lambda s: s.rolling(20, min_periods=20).mean())
    close_std20 = g["Close"].transform(lambda s: s.rolling(20, min_periods=20).std())
    vol_ma5 = g["Volume"].transform(lambda s: s.rolling(5, min_periods=5).mean())
    vol_ma20 = g["Volume"].transform(lambda s: s.rolling(20, min_periods=20).mean())
    d["Volatility_5"] = g["Return_1"].transform(lambda s: s.rolling(5, min_periods=5).std())
    d["Volatility_20"] = g["Return_1"].transform(lambda s: s.rolling(20, min_periods=20).std())
    d["RSI_14"] = g["Close"].transform(lambda s: pd.Series(_compute_rsi(s, 14), index=s.index))
    d["BB_Position_20"] = np.where(
        close_std20 > 0, (d["Close"] - d["MA20"]) / (2.0 * close_std20), 0.0
    )
    d["Volume_Ratio_5_20"] = np.where(vol_ma20 > 0, vol_ma5 / vol_ma20, 1.0)
    d["Close_Log"] = np.log(d["Close"])
    d["Open_Ratio"] = d["Open"] / d["Close"]
    d["High_Ratio"] = d["High"] / d["Close"]
    d["Low_Ratio"] = d["Low"] / d["Close"]
    d["Volume_Log"] = np.log1p(d["Volume"].clip(lower=0))
    d["MA5_Ratio"] = d["MA5"] / d["Close"]
    d["MA20_Ratio"] = d["MA20"] / d["Close"]
    d["Range_Ratio"] = (d["High"] - d["Low"]) / d["Close"]

    # Causal cross-sectional market context (computed strictly at date t).
    d["Market_Median_Return_1"] = d.groupby("Date")["Return_1"].transform("median")
    d["Relative_Return_1"] = d["Return_1"] - d["Market_Median_Return_1"]

    d["Target_Next_Open"] = g["Open"].shift(-1)
    d["Target_Next_Close"] = g["Close"].shift(-1)
    d["Target_Next_Date"] = g["Date"].shift(-1)
    d["Target_Next_Return"] = d["Target_Next_Close"] / d["Close"] - 1.0
    d["Target_Direction"] = (d["Target_Next_Return"] > 0).astype("int8")
    # Last observed direction is a deliberately simple, leakage-free baseline.
    d["Last_Direction"] = (d["Return_1"] > 0).astype("int8")
    d = d.replace([np.inf, -np.inf], np.nan)
    d = d.dropna(subset=NUMERIC)
    if require_target:
        d = d.dropna(subset=["Target_Next_Close", "Target_Next_Date", "Target_Next_Return"])
    return d.sort_values(["Date", "Ticker"]).reset_index(drop=True)


def _preprocessor():
    num = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    cat = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([("num", num, NUMERIC), ("ticker", cat, CATEGORICAL)])


def _time_split(df: pd.DataFrame, test_fraction: float = 0.2):
    # Split by the date being predicted, not the date of the feature row.
    dates = np.array(sorted(pd.to_datetime(df["Target_Next_Date"]).unique()))
    if len(dates) < 30:
        raise ValueError("Cần tối thiểu 30 ngày mục tiêu để chia train/test theo thời gian.")
    cut = max(1, int(len(dates) * (1 - test_fraction)))
    cutoff = pd.Timestamp(dates[cut])
    train = df[pd.to_datetime(df["Target_Next_Date"]) < cutoff].copy()
    test = df[pd.to_datetime(df["Target_Next_Date"]) >= cutoff].copy()
    if train.empty or test.empty:
        raise ValueError("Không tạo được tập train/test theo thời gian.")
    return train, test, cutoff


def _internal_val_split(train: pd.DataFrame, val_fraction: float = 0.15):
    """Chronological Train_Sub / Val split inside Train for unbiased model selection."""
    dates = np.array(sorted(pd.to_datetime(train["Target_Next_Date"]).unique()))
    if len(dates) < 20:
        return None, None
    cut = max(10, int(len(dates) * (1 - val_fraction)))
    if cut >= len(dates):
        return None, None
    val_cutoff = pd.Timestamp(dates[cut])
    sub_train = train[pd.to_datetime(train["Target_Next_Date"]) < val_cutoff].copy()
    val = train[pd.to_datetime(train["Target_Next_Date"]) >= val_cutoff].copy()
    if sub_train.empty or val.empty:
        return None, None
    return sub_train, val


def _reg_models(fast_mode: bool = False):
    if fast_mode:
        return {
            "Linear Regression": LinearRegression(),
            "Ridge Regression": Ridge(alpha=10.0),
            "KNN Regressor": KNeighborsRegressor(n_neighbors=11, weights="distance", n_jobs=-1),
            "Decision Tree": DecisionTreeRegressor(max_depth=5, min_samples_leaf=12, random_state=42),
            "Random Forest": RandomForestRegressor(
                n_estimators=45, max_depth=7, min_samples_leaf=12,
                max_features="sqrt", n_jobs=-1, random_state=42,
            ),
            "HistGradientBoosting": HistGradientBoostingRegressor(
                max_depth=4, learning_rate=0.07, max_iter=60,
                min_samples_leaf=20, l2_regularization=1.0, random_state=42,
            ),
        }
    return {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=10.0),
        "KNN Regressor": KNeighborsRegressor(n_neighbors=11, weights="distance", n_jobs=-1),
        "Decision Tree": DecisionTreeRegressor(max_depth=5, min_samples_leaf=12, random_state=42),
        "Random Forest": RandomForestRegressor(
            n_estimators=100, max_depth=8, min_samples_leaf=10,
            max_features="sqrt", n_jobs=-1, random_state=42,
        ),
        "HistGradientBoosting": HistGradientBoostingRegressor(
            max_depth=5, learning_rate=0.05, max_iter=100,
            min_samples_leaf=20, l2_regularization=1.0, random_state=42,
        ),
    }


def _clf_models(fast_mode: bool = False):
    if fast_mode:
        return {
            "Logistic Regression": LogisticRegression(max_iter=500, class_weight="balanced"),
            "KNN Classifier": KNeighborsClassifier(n_neighbors=11, weights="distance", n_jobs=-1),
            "Decision Tree": DecisionTreeClassifier(
                max_depth=5, min_samples_leaf=12, class_weight="balanced", random_state=42
            ),
            "Random Forest": RandomForestClassifier(
                n_estimators=55, max_depth=8, min_samples_leaf=10,
                max_features="sqrt", class_weight="balanced_subsample", n_jobs=-1, random_state=42,
            ),
            "HistGradientBoosting": HistGradientBoostingClassifier(
                max_depth=4, learning_rate=0.07, max_iter=60,
                min_samples_leaf=20, l2_regularization=1.0,
                class_weight="balanced", random_state=42,
            ),
        }
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "KNN Classifier": KNeighborsClassifier(n_neighbors=11, weights="distance", n_jobs=-1),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=5, min_samples_leaf=12, class_weight="balanced", random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=120, max_depth=10, min_samples_leaf=8,
            max_features="sqrt", class_weight="balanced_subsample", n_jobs=-1, random_state=42,
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_depth=5, learning_rate=0.05, max_iter=100,
            min_samples_leaf=20, l2_regularization=1.0,
            class_weight="balanced", random_state=42,
        ),
    }


def _date_block_cv(train: pd.DataFrame, n_splits: int = 3):
    dates = np.array(sorted(pd.to_datetime(train["Target_Next_Date"]).unique()))
    if len(dates) < n_splits + 10:
        raise ValueError("Không đủ ngày trong train để tạo walk-forward folds.")
    starts = np.linspace(max(10, int(len(dates) * 0.4)), len(dates) - 1, n_splits, dtype=int)
    splits = []
    target_dates = pd.to_datetime(train["Target_Next_Date"])
    for i, start in enumerate(starts):
        end = starts[i + 1] if i + 1 < len(starts) else len(dates)
        tr_dates, va_dates = set(dates[:start]), set(dates[start:end])
        tr_idx = np.flatnonzero(target_dates.isin(tr_dates).to_numpy())
        va_idx = np.flatnonzero(target_dates.isin(va_dates).to_numpy())
        if len(tr_idx) and len(va_idx):
            splits.append((tr_idx, va_idx))
    if len(splits) < 2:
        raise ValueError("Không đủ folds walk-forward hợp lệ.")
    return splits


def _reg_price_metrics(y_true_return, pred_return, close_now):
    y_ret = y_true_return.to_numpy(dtype=float)
    p_ret = np.asarray(pred_return, dtype=float)
    actual = close_now.to_numpy(dtype=float) * (1 + y_ret)
    pred = close_now.to_numpy(dtype=float) * (1 + p_ret)
    dir_acc = float(((y_ret > 0) == (p_ret > 0)).mean()) if len(y_ret) else np.nan
    return {
        "MAE": mean_absolute_error(actual, pred),
        "RMSE": mean_squared_error(actual, pred) ** 0.5,
        "R2": r2_score(actual, pred),
        "Return_MAE": mean_absolute_error(y_ret, p_ret),
        "Direction_Acc": dir_acc,
    }


def _build_pipeline(name: str, estimator):
    if name.startswith("KNN"):
        return Pipeline([
            ("prep", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())])),
            ("model", estimator),
        ])
    return Pipeline([("prep", _preprocessor()), ("model", estimator)])


def _fit_subset_for_model(name: str, df: pd.DataFrame, *, fast_mode: bool = False):
    if name.startswith("KNN"):
        cap = 1800 if fast_mode else 3500
        return df.sort_values(["Date", "Ticker"]).tail(min(cap, len(df)))
    return df


def summarize_win_loss_metrics(
    predictions: pd.DataFrame,
    *,
    best_name: str,
    task: str,
) -> dict[str, Any]:
    """Compute transparent out-of-sample Win/Loss % & directional return breakdown."""
    if predictions is None or predictions.empty:
        return {"has_data": False, "model_breakdown": []}

    model_breakdown: list[dict[str, Any]] = []
    best_summary: dict[str, Any] = {"has_data": False}

    for model_name, grp in predictions.groupby("Model", sort=False):
        if task == "regression":
            if "Actual_Return" in grp.columns:
                actual_ret = pd.to_numeric(grp["Actual_Return"], errors="coerce")
            elif {"Prediction", "Target_Next_Close"}.issubset(grp.columns) and "Predicted_Return" in grp.columns:
                actual_ret = pd.to_numeric(grp["Target_Next_Close"], errors="coerce") * 0.0
            else:
                actual_ret = pd.Series(np.nan, index=grp.index)
            pred_ret = pd.to_numeric(grp.get("Predicted_Return"), errors="coerce")
            valid_mask = actual_ret.notna() & pred_ret.notna()
            sub = grp.loc[valid_mask]
            if sub.empty:
                continue
            a_r = actual_ret.loc[valid_mask].to_numpy(dtype=float)
            p_r = pred_ret.loc[valid_mask].to_numpy(dtype=float)
            actual_dir = (a_r > 0).astype(int)
            pred_dir = (p_r > 0).astype(int)
        else:
            if not {"Target_Direction", "Prediction"}.issubset(grp.columns):
                continue
            actual_dir = pd.to_numeric(grp["Target_Direction"], errors="coerce").fillna(0).astype(int).to_numpy()
            pred_dir = pd.to_numeric(grp["Prediction"], errors="coerce").fillna(0).astype(int).to_numpy()
            a_r = (
                pd.to_numeric(grp["Actual_Return"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
                if "Actual_Return" in grp.columns
                else np.where(actual_dir == 1, 0.01, -0.01)
            )

        total = int(len(actual_dir))
        if total == 0:
            continue
        win_mask = actual_dir == pred_dir
        win_count = int(win_mask.sum())
        loss_count = total - win_count
        win_rate = float(win_count / total * 100.0)
        loss_rate = float(100.0 - win_rate)

        buy_mask = pred_dir == 1
        buy_signals = int(buy_mask.sum())
        buy_win = int((buy_mask & (actual_dir == 1)).sum())
        buy_loss = buy_signals - buy_win
        buy_win_rate = float(buy_win / buy_signals * 100.0) if buy_signals > 0 else 0.0
        buy_loss_rate = float(100.0 - buy_win_rate) if buy_signals > 0 else 0.0

        # Long-only directional edge: realized return when model predicts UP vs DOWN
        signed_ret = np.where(pred_dir == 1, a_r, -a_r) * 100.0
        avg_win_ret = float(np.abs(signed_ret[win_mask]).mean()) if win_count > 0 else 0.0
        avg_loss_ret = float(np.abs(signed_ret[~win_mask]).mean()) if loss_count > 0 else 0.0
        expectancy = float(signed_ret.mean()) if total > 0 else 0.0
        gross_gain = float(signed_ret[signed_ret > 0].sum())
        gross_loss = float(-signed_ret[signed_ret < 0].sum())
        profit_factor = float(gross_gain / gross_loss) if gross_loss > 1e-9 else np.nan

        row_info = {
            "has_data": True,
            "model": str(model_name),
            "total_cases": total,
            "win_count": win_count,
            "loss_count": loss_count,
            "win_rate_pct": round(win_rate, 2),
            "loss_rate_pct": round(loss_rate, 2),
            "buy_signals": buy_signals,
            "buy_win_count": buy_win,
            "buy_loss_count": buy_loss,
            "buy_win_rate_pct": round(buy_win_rate, 2),
            "buy_loss_rate_pct": round(buy_loss_rate, 2),
            "avg_win_return_pct": round(avg_win_ret, 3),
            "avg_loss_return_pct": round(avg_loss_ret, 3),
            "expectancy_pct": round(expectancy, 3),
            "profit_factor": round(profit_factor, 2) if np.isfinite(profit_factor) else None,
        }
        model_breakdown.append(row_info)
        if str(model_name) == str(best_name):
            best_summary = dict(row_info)

    if not best_summary.get("has_data") and model_breakdown:
        best_summary = dict(model_breakdown[0])
    best_summary["model_breakdown"] = model_breakdown
    return best_summary


def run_experiments(
    raw: pd.DataFrame,
    task: str,
    tune: bool = True,
    calibrate: bool = False,
    log_to_db: bool = True,
    db_path: str | Path | None = None,
    fast_mode: bool = False,
):
    if task not in {"regression", "classification"}:
        raise ValueError("task phải là regression hoặc classification")
    t_start = time.perf_counter()
    logger.info(
        "Starting supervised experiment: task=%s, tune=%s, calibrate=%s, fast_mode=%s, raw_rows=%d",
        task, tune, calibrate, fast_mode, len(raw),
    )
    frame = make_supervised_frame(raw)
    if fast_mode and len(frame) > 18000:
        frame = frame.sort_values(["Target_Next_Date", "Ticker"]).tail(18000).reset_index(drop=True)
    train, test, cutoff = _time_split(frame)
    sub_train, val = _internal_val_split(train)
    use_val_selection = sub_train is not None and val is not None
    ycol = "Target_Next_Return" if task == "regression" else "Target_Direction"
    models = _reg_models(fast_mode=fast_mode) if task == "regression" else _clf_models(fast_mode=fast_mode)
    rows, fitted, prediction_frames = [], {}, []

    # Baselines are explicit and always reported.
    if task == "regression":
        baseline_return = np.zeros(len(test))
        bm = _reg_price_metrics(test[ycol], baseline_return, test["Close"])
        rows.append({
            "Model": "Naive Persistence (Close[t+1]=Close[t])",
            "Val_RMSE": np.nan,
            "Train_MAE": np.nan, "Test_MAE": bm["MAE"],
            "Train_RMSE": np.nan, "Test_RMSE": bm["RMSE"],
            "Test_Return_MAE": bm["Return_MAE"],
            "Train_R2": np.nan, "Test_R2": bm["R2"],
            "Generalization_Gap_RMSE": np.nan,
        })
        base_pred = test[["Date", "Target_Next_Date", "Ticker", "Target_Next_Close"]].copy()
        base_pred["Model"] = "Naive Persistence (Close[t+1]=Close[t])"
        base_pred["Actual_Return"] = test["Target_Next_Return"].to_numpy()
        base_pred["Predicted_Return"] = 0.0
        base_pred["Prediction"] = test["Close"].to_numpy()
        prediction_frames.append(base_pred)
    else:
        majority = int(train[ycol].mode().iloc[0])
        baselines = {
            "Naive Majority Class": np.full(len(test), majority, dtype=int),
            "Naive Last Direction": test["Last_Direction"].to_numpy(dtype=int),
        }
        for name, pred in baselines.items():
            rows.append({
                "Model": name, "Val_F1": np.nan, "Train_Accuracy": np.nan,
                "Test_Accuracy": accuracy_score(test[ycol], pred),
                "Train_F1": np.nan,
                "Test_Precision": precision_score(test[ycol], pred, zero_division=0),
                "Test_Recall": recall_score(test[ycol], pred, zero_division=0),
                "Test_F1": f1_score(test[ycol], pred, zero_division=0),
                "Test_ROC_AUC": np.nan, "Test_Brier": np.nan,
                "Generalization_Gap_F1": np.nan,
            })
            pred_frame = test[["Date", "Target_Next_Date", "Ticker", "Target_Direction"]].copy()
            pred_frame["Model"] = name
            pred_frame["Actual_Return"] = test["Target_Next_Return"].to_numpy()
            pred_frame["Prediction"] = pred
            pred_frame["Probability_Up"] = np.nan
            prediction_frames.append(pred_frame)

    for name, estimator in models.items():
        cols = NUMERIC if name.startswith("KNN") else FEATURES

        val_score = np.nan
        platt_cal: LogisticRegression | None = None
        if use_val_selection:
            val_pipe = _build_pipeline(name, clone(estimator))
            sub_fit = _fit_subset_for_model(name, sub_train, fast_mode=fast_mode)
            val_pipe.fit(sub_fit[cols], sub_fit[ycol])
            val_pred = val_pipe.predict(val[cols])
            if task == "regression":
                val_score = _reg_price_metrics(val[ycol], val_pred, val["Close"])["RMSE"]
            else:
                val_score = float(f1_score(val[ycol], val_pred, zero_division=0))
                if calibrate and hasattr(val_pipe, "predict_proba"):
                    val_probs = val_pipe.predict_proba(val[cols])[:, 1]
                    platt_cal = _fit_platt_calibrator(val_probs, val[ycol])

        pipe = _build_pipeline(name, clone(estimator))
        fit_df = _fit_subset_for_model(name, train, fast_mode=fast_mode)
        X_train, y_train = fit_df[cols], fit_df[ycol]
        X_test, y_test = test[cols], test[ycol]
        pipe.fit(X_train, y_train)

        eval_model = PlattCalibratedModel(pipe, platt_cal) if (task == "classification" and platt_cal is not None) else pipe
        train_pred = eval_model.predict(X_train)
        test_pred = eval_model.predict(X_test)
        fitted[name] = eval_model

        if task == "regression":
            train_m = _reg_price_metrics(y_train, train_pred, fit_df["Close"])
            test_m = _reg_price_metrics(y_test, test_pred, test["Close"])
            row = {
                "Model": name,
                "Val_RMSE": val_score,
                "Train_MAE": train_m["MAE"], "Test_MAE": test_m["MAE"],
                "Train_RMSE": train_m["RMSE"], "Test_RMSE": test_m["RMSE"],
                "Test_Return_MAE": test_m["Return_MAE"],
                "Train_R2": train_m["R2"], "Test_R2": test_m["R2"],
                "Generalization_Gap_RMSE": test_m["RMSE"] - train_m["RMSE"],
            }
            pred_frame = test[["Date", "Target_Next_Date", "Ticker", "Target_Next_Close"]].copy()
            pred_frame["Model"] = name
            pred_frame["Actual_Return"] = test["Target_Next_Return"].to_numpy()
            pred_frame["Predicted_Return"] = test_pred
            pred_frame["Prediction"] = test["Close"].to_numpy() * (1 + test_pred)
        else:
            probabilities = eval_model.predict_proba(X_test)[:, 1]
            train_f1 = f1_score(y_train, train_pred, zero_division=0)
            test_f1 = f1_score(y_test, test_pred, zero_division=0)
            row = {
                "Model": name,
                "Val_F1": val_score,
                "Train_Accuracy": accuracy_score(y_train, train_pred),
                "Test_Accuracy": accuracy_score(y_test, test_pred),
                "Train_F1": train_f1,
                "Test_Precision": precision_score(y_test, test_pred, zero_division=0),
                "Test_Recall": recall_score(y_test, test_pred, zero_division=0),
                "Test_F1": test_f1,
                "Test_ROC_AUC": roc_auc_score(y_test, probabilities) if y_test.nunique() == 2 else np.nan,
                "Test_Brier": brier_score_loss(y_test, probabilities) if y_test.nunique() == 2 else np.nan,
                "Generalization_Gap_F1": train_f1 - test_f1,
            }
            pred_frame = test[["Date", "Target_Next_Date", "Ticker", "Target_Direction"]].copy()
            pred_frame["Model"] = name
            pred_frame["Actual_Return"] = test["Target_Next_Return"].to_numpy()
            pred_frame["Prediction"] = test_pred
            pred_frame["Probability_Up"] = probabilities
        rows.append(row)
        prediction_frames.append(pred_frame)

    metrics = pd.DataFrame(rows)
    tuning = None
    if tune:
        rf = _reg_models(fast_mode=fast_mode)["Random Forest"] if task == "regression" else _clf_models(fast_mode=fast_mode)["Random Forest"]
        pipe = Pipeline([("prep", _preprocessor()), ("model", rf)])
        grid = {
            "model__n_estimators": [40, 70] if fast_mode else [60, 120],
            "model__max_depth": [5, 7] if fast_mode else [5, 8],
            "model__min_samples_leaf": [10] if fast_mode else [8, 16],
            "model__max_features": ["sqrt"],
        }
        scoring = "neg_root_mean_squared_error" if task == "regression" else "f1"
        search = GridSearchCV(
            pipe, grid, scoring=scoring, cv=_date_block_cv(train),
            n_jobs=-1, refit=True, error_score="raise",
        )
        search.fit(train[FEATURES], train[ycol])
        tuned = search.best_estimator_

        val_tuned = np.nan
        platt_tuned: LogisticRegression | None = None
        if use_val_selection:
            val_pipe = clone(tuned)
            val_pipe.fit(sub_train[FEATURES], sub_train[ycol])
            vp = val_pipe.predict(val[FEATURES])
            if task == "regression":
                val_tuned = _reg_price_metrics(val[ycol], vp, val["Close"])["RMSE"]
            else:
                val_tuned = float(f1_score(val[ycol], vp, zero_division=0))
                if calibrate:
                    platt_tuned = _fit_platt_calibrator(val_pipe.predict_proba(val[FEATURES])[:, 1], val[ycol])

        eval_tuned = PlattCalibratedModel(tuned, platt_tuned) if (task == "classification" and platt_tuned is not None) else tuned
        pred = eval_tuned.predict(test[FEATURES])
        if task == "regression":
            trp = eval_tuned.predict(train[FEATURES])
            train_m = _reg_price_metrics(train[ycol], trp, train["Close"])
            test_m = _reg_price_metrics(test[ycol], pred, test["Close"])
            row = {
                "Model": "Random Forest (tuned)",
                "Val_RMSE": val_tuned,
                "Train_MAE": train_m["MAE"], "Test_MAE": test_m["MAE"],
                "Train_RMSE": train_m["RMSE"], "Test_RMSE": test_m["RMSE"],
                "Test_Return_MAE": test_m["Return_MAE"],
                "Train_R2": train_m["R2"], "Test_R2": test_m["R2"],
                "Generalization_Gap_RMSE": test_m["RMSE"] - train_m["RMSE"],
                "Best_Params": json.dumps(search.best_params_),
            }
            pred_frame = test[["Date", "Target_Next_Date", "Ticker", "Target_Next_Close"]].copy()
            pred_frame["Model"] = "Random Forest (tuned)"
            pred_frame["Actual_Return"] = test["Target_Next_Return"].to_numpy()
            pred_frame["Predicted_Return"] = pred
            pred_frame["Prediction"] = test["Close"].to_numpy() * (1 + pred)
        else:
            prob = eval_tuned.predict_proba(test[FEATURES])[:, 1]
            trp = eval_tuned.predict(train[FEATURES])
            trf = f1_score(train[ycol], trp, zero_division=0)
            tef = f1_score(test[ycol], pred, zero_division=0)
            row = {
                "Model": "Random Forest (tuned)",
                "Val_F1": val_tuned,
                "Train_Accuracy": accuracy_score(train[ycol], trp),
                "Test_Accuracy": accuracy_score(test[ycol], pred),
                "Train_F1": trf,
                "Test_Precision": precision_score(test[ycol], pred, zero_division=0),
                "Test_Recall": recall_score(test[ycol], pred, zero_division=0),
                "Test_F1": tef,
                "Test_ROC_AUC": roc_auc_score(test[ycol], prob) if test[ycol].nunique() == 2 else np.nan,
                "Test_Brier": brier_score_loss(test[ycol], prob) if test[ycol].nunique() == 2 else np.nan,
                "Generalization_Gap_F1": trf - tef,
                "Best_Params": json.dumps(search.best_params_),
            }
            pred_frame = test[["Date", "Target_Next_Date", "Ticker", "Target_Direction"]].copy()
            pred_frame["Model"] = "Random Forest (tuned)"
            pred_frame["Actual_Return"] = test["Target_Next_Return"].to_numpy()
            pred_frame["Prediction"] = pred
            pred_frame["Probability_Up"] = prob
        metrics = pd.concat([metrics, pd.DataFrame([row])], ignore_index=True)
        fitted["Random Forest (tuned)"] = eval_tuned
        prediction_frames.append(pred_frame)
        tuning = {"best_params": search.best_params_, "best_cv_score": float(search.best_score_)}

    eligible = metrics[~metrics["Model"].str.startswith("Naive")].copy()
    val_col = "Val_RMSE" if task == "regression" else "Val_F1"
    test_col = "Test_RMSE" if task == "regression" else "Test_F1"
    rank_col = val_col if use_val_selection and eligible[val_col].notna().any() else test_col
    best_row = eligible.sort_values(rank_col, ascending=(task == "regression")).iloc[0]
    best_name = str(best_row["Model"])
    best = fitted[best_name]
    predictions = pd.concat(prediction_frames, ignore_index=True, sort=False)

    importance = None
    importance_model = fitted.get("Random Forest (tuned)", fitted.get("Random Forest"))
    if importance_model is not None:
        base_imp = getattr(importance_model, "base_estimator", importance_model)
        estimator = base_imp.named_steps["model"]
        if hasattr(estimator, "feature_importances_"):
            names = base_imp.named_steps["prep"].get_feature_names_out()
            importance = pd.DataFrame({
                "Feature": names, "Importance": estimator.feature_importances_
            }).sort_values("Importance", ascending=False)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best, MODEL_DIR / f"{task}_best.joblib")
    metrics.to_csv(MODEL_DIR / f"{task}_metrics.csv", index=False, encoding="utf-8-sig")
    predictions.to_csv(MODEL_DIR / f"{task}_predictions.csv", index=False, encoding="utf-8-sig")
    if importance is not None:
        importance.to_csv(MODEL_DIR / f"{task}_feature_importance.csv", index=False, encoding="utf-8-sig")
    win_loss = summarize_win_loss_metrics(predictions, best_name=best_name, task=task)
    elapsed_sec = round(time.perf_counter() - t_start, 2)
    metadata = {
        "task": task, "best_model": best_name,
        "selection_metric": rank_col,
        "calibrated": bool(calibrate and task == "classification"),
        "fast_mode": bool(fast_mode),
        "training_seconds": elapsed_sec,
        "win_loss_summary": win_loss,
        "train_rows": len(train), "test_rows": len(test),
        "test_start": str(cutoff.date()),
        "test_start_target_date": str(cutoff.date()),
        "features": FEATURES, "target": ycol, "tuning": tuning,
        "split_method": "chronological by Target_Next_Date; internal validation selects best_model",
        "knn_training_sample_max": 1800 if fast_mode else 3500,
        "source_note": "Packaged history is identified as CafeF, not Vietstock. Verify price basis and corporate actions.",
    }
    (MODEL_DIR / f"{task}_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Record run in SQLite Model Registry (skip default DB when tests patch MODEL_DIR)
    should_log_db = log_to_db and (db_path is not None or MODEL_DIR == _DEFAULT_MODEL_DIR)
    if should_log_db:
        try:
            db = AnalyticsDB(db_path or DEFAULT_DB_PATH)
            run_id = db.log_model_run(
                task=task,
                best_model=best_name,
                selection_metric=rank_col,
                calibrated=bool(calibrate and task == "classification"),
                train_rows=len(train),
                test_rows=len(test),
                test_start=str(cutoff.date()),
                best_val_score=best_row.get(val_col),
                best_test_score=best_row.get(test_col),
                metrics=metrics,
            )
            metadata["registry_run_id"] = run_id
        except Exception as exc:
            logger.warning("Failed to log model run to SQLite registry: %s", exc)

    logger.info(
        "Completed supervised experiment: task=%s, best=%s (by %s), calibrated=%s, train=%d, test=%d",
        task, best_name, rank_col, metadata["calibrated"], len(train), len(test),
    )
    return {
        "frame": frame, "train": train, "test": test, "cutoff": cutoff,
        "metrics": metrics, "models": fitted, "best_name": best_name,
        "best_model": best, "predictions": predictions,
        "importance": importance, "metadata": metadata, "tuning": tuning,
        "win_loss": win_loss,
    }


def predict_new_rows(raw: pd.DataFrame, task: str, ticker: str | None = None):
    path = MODEL_DIR / f"{task}_best.joblib"
    if not path.exists():
        raise FileNotFoundError(f"Chưa có mô hình {task}; hãy huấn luyện trước.")
    frame = make_supervised_frame(raw, require_target=False)
    if ticker is not None and not frame.empty:
        frame = frame.loc[frame["Ticker"].eq(ticker.strip().upper())].copy()
    if frame.empty:
        return pd.DataFrame(columns=["Date", "Ticker", "Prediction"])
    model = joblib.load(path)
    out = frame[["Date", "Ticker"] + NUMERIC].copy()
    if hasattr(model, "feature_names_in_"):
        model_features = list(model.feature_names_in_)
    elif isinstance(model.named_steps.get("model"), (KNeighborsClassifier, KNeighborsRegressor)):
        model_features = NUMERIC
    else:
        model_features = FEATURES
    predicted = model.predict(frame[model_features])
    if task == "regression":
        out["Predicted_Return"] = predicted
        out["Prediction"] = frame["Close"].to_numpy() * (1 + predicted)
    else:
        out["Prediction"] = predicted
        if hasattr(model, "predict_proba"):
            out["Probability_Up"] = model.predict_proba(frame[model_features])[:, 1]
    return out


def walk_forward_backtest_summary(
    predictions: pd.DataFrame,
    task: str,
    model_name: str | None = None,
) -> pd.DataFrame:
    """Summarize chronological out-of-sample prediction stability month by month."""
    if predictions is None or predictions.empty:
        return pd.DataFrame()
    df = predictions.copy()
    if model_name is not None:
        df = df[df["Model"].eq(model_name)].copy()
    if df.empty or "Target_Next_Date" not in df.columns:
        return pd.DataFrame()

    df["Month"] = pd.to_datetime(df["Target_Next_Date"], errors="coerce").dt.strftime("%Y-%m")
    df = df.dropna(subset=["Month"])
    rows: list[dict] = []
    for month, grp in df.groupby("Month", sort=True):
        if task == "regression" and {"Target_Next_Close", "Prediction"}.issubset(grp.columns):
            err = pd.to_numeric(grp["Prediction"], errors="coerce") - pd.to_numeric(grp["Target_Next_Close"], errors="coerce")
            rmse = float(np.sqrt(np.mean(err ** 2)))
            mae = float(np.mean(np.abs(err)))
            entry = {"Tháng": month, "Số mẫu": int(len(grp)), "RMSE": round(rmse, 4), "MAE": round(mae, 4)}
            if {"Close", "Target_Next_Return"}.issubset(grp.columns):
                pred_ret = grp["Prediction"] / grp["Close"] - 1.0
                hit = ((pred_ret > 0) == (grp["Target_Next_Return"] > 0)).mean() * 100.0
                entry["Đúng hướng (%)"] = round(float(hit), 2)
            rows.append(entry)
        elif task == "classification" and {"Target_Direction", "Prediction"}.issubset(grp.columns):
            y_true = grp["Target_Direction"].astype(int)
            y_pred = grp["Prediction"].astype(int)
            acc = accuracy_score(y_true, y_pred) * 100.0
            entry = {"Tháng": month, "Số mẫu": int(len(grp)), "Accuracy (%)": round(float(acc), 2)}
            if "Probability_Up" in grp.columns:
                entry["P(Tăng) TB"] = round(float(pd.to_numeric(grp["Probability_Up"], errors="coerce").mean()), 4)
            rows.append(entry)
    return pd.DataFrame(rows)


def build_live_forecast_board(
    raw: pd.DataFrame,
    *,
    price_multiplier: float = 1000.0,
) -> pd.DataFrame:
    """Combine saved regression & classification models to score latest Research Data rows across all tickers."""
    reg_path = MODEL_DIR / "regression_best.joblib"
    clf_path = MODEL_DIR / "classification_best.joblib"
    if not reg_path.exists() and not clf_path.exists():
        return pd.DataFrame()

    frame = make_supervised_frame(raw, require_target=False)
    if frame.empty:
        return pd.DataFrame()
    latest = frame.sort_values(["Ticker", "Date"], kind="stable").groupby("Ticker", as_index=False).last()
    board = pd.DataFrame({
        "Ticker": latest["Ticker"].astype(str),
        "Ngày dữ liệu": pd.to_datetime(latest["Date"]).dt.strftime("%Y-%m-%d"),
        "Đóng cửa gần nhất (VND)": np.round(latest["Close"].to_numpy() * price_multiplier, 0),
    })

    if reg_path.exists():
        reg_model = joblib.load(reg_path)
        reg_cols = list(reg_model.feature_names_in_) if hasattr(reg_model, "feature_names_in_") else (
            NUMERIC if isinstance(reg_model.named_steps.get("model"), KNeighborsRegressor) else FEATURES
        )
        pred_ret = np.asarray(reg_model.predict(latest[reg_cols]), dtype=float)
        board["Dự báo lợi suất (%)"] = np.round(pred_ret * 100.0, 2)
        board["Giá mục tiêu t+1 (VND)"] = np.round(latest["Close"].to_numpy() * (1.0 + pred_ret) * price_multiplier, 0)

    if clf_path.exists():
        clf_model = joblib.load(clf_path)
        clf_cols = list(clf_model.feature_names_in_) if hasattr(clf_model, "feature_names_in_") else (
            NUMERIC if isinstance(getattr(clf_model, "named_steps", {}).get("model"), KNeighborsClassifier) else FEATURES
        )
        prob_up = np.asarray(clf_model.predict_proba(latest[clf_cols])[:, 1], dtype=float)
        board["Xác suất tăng (%)"] = np.round(prob_up * 100.0, 1)

    signals = []
    for _, row in board.iterrows():
        p_up = row.get("Xác suất tăng (%)")
        exp_r = row.get("Dự báo lợi suất (%)")
        if pd.notna(p_up) and pd.notna(exp_r):
            if p_up >= 55.0 and exp_r > 0:
                signals.append("TĂNG (Đồng thuận)")
            elif p_up <= 45.0 and exp_r < 0:
                signals.append("GIẢM (Đồng thuận)")
            else:
                signals.append("TRUNG TÍNH")
        elif pd.notna(p_up):
            signals.append("TĂNG" if p_up >= 55.0 else ("GIẢM" if p_up <= 45.0 else "TRUNG TÍNH"))
        elif pd.notna(exp_r):
            signals.append("TĂNG" if exp_r > 0.2 else ("GIẢM" if exp_r < -0.2 else "TRUNG TÍNH"))
        else:
            signals.append("CHƯA RÕ")
    board["Tín hiệu tổng hợp"] = signals
    return board.sort_values("Ticker").reset_index(drop=True)
