from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_curve
import streamlit as st

from src.currency import format_display_money, get_active_fx_rate
from src.dashboard_ui import (
    render_kpi_grid,
    render_page_header,
    render_section_heading,
)
from src.data.cache import build_market_board_snapshot_cached, clear_data_caches, load_processed_cached
from src.data.database import AnalyticsDB, DEFAULT_INITIAL_CASH_VND, HOSE_LOT_SIZE, PaperTradingError
from src.data.research import PROJECT_ROOT, merge_staging
from src.echarts_charts import (
    render_echarts_bar,
    render_echarts_donut,
    render_echarts_grouped_bar,
    render_echarts_heatmap,
    render_echarts_line,
    render_echarts_xy_lines,
)
from src.data.stock_data import (
    StockFileError,
    read_stock_file,
    save_original_file,
    suggest_column_mapping,
    validate_stock_frame,
)
from src.features.market_board import (
    CAFEF_PRICE_MULTIPLIER as BOARD_MULTIPLIER,
    hose_price_bounds_vnd,
    hose_tick_size_vnd,
    round_to_hose_tick,
)
from src.i18n import tr
from src.models.supervised import (
    MODEL_DIR,
    build_live_forecast_board,
    compute_calibration_curve,
    make_supervised_frame,
    predict_new_rows,
    run_experiments,
    summarize_win_loss_metrics,
    walk_forward_backtest_summary,
)
from src.trading.paper import (
    append_paper_journal,
    backtest_direction_signals,
    backtest_hose_realistic,
    load_paper_journal,
)
from src.trading.usd_paper import USDPaperTrading, USDTradingError

JOURNAL_PATH = PROJECT_ROOT / "data" / "paper_trading" / "signal_journal.csv"
CAFEF_PRICE_MULTIPLIER = 1000.0  # CafeF Close is quoted in thousands of VND

_prefs_root = st.session_state.get("user_prefs") or {}
_lang = "en" if str(_prefs_root.get("language", "vi")).lower() == "en" else "vi"

render_page_header(
    "EXECUTION / MODELS & TRADING",
    tr("Mô hình & Giao dịch", "Models & Trading", _lang),
    tr(
        "Huấn luyện nhanh, phân tích tỷ lệ Thắng/Thua ngoài mẫu, kiểm chứng Backtest chuẩn HOSE (Open t+1, Lô 100 cp, T+2, ±7%, Thuế 0.1%) & Giao dịch giả lập.",
        "Fast ML training, out-of-sample Win/Loss breakdown, HOSE rule backtesting (Open t+1, 100-share lots, T+2, ±7%, 0.1% tax) & Paper Trading.",
        _lang,
    ),
)

try:
    raw = load_processed_cached()
except Exception as exc:
    st.error(tr(f"Không đọc được dữ liệu: {exc}", f"Unable to load data: {exc}", _lang))
    st.stop()

raw["Date"] = pd.to_datetime(raw["Date"], errors="coerce")
raw = raw.sort_values(["Ticker", "Date"])

@st.cache_resource
def _get_analytics_db() -> AnalyticsDB:
    return AnalyticsDB()


db = _get_analytics_db()
latest_close_rows = raw.dropna(subset=["Date", "Close"]).groupby("Ticker", as_index=False).last()
latest_prices_vnd = {
    str(r.Ticker): float(r.Close) * CAFEF_PRICE_MULTIPLIER
    for r in latest_close_rows.itertuples(index=False)
}
latest_market_date = raw["Date"].max().strftime("%Y-%m-%d")

render_kpi_grid([
    {
        "icon": "layers",
        "label": tr("Mã cổ phiếu khả dụng", "Available Tickers", _lang),
        "value": str(raw["Ticker"].nunique()),
        "caption": tr("Sẵn sàng huấn luyện & khớp lệnh", "Ready for training & order execution", _lang),
    },
    {
        "icon": "database",
        "label": tr("Tổng bản ghi huấn luyện", "Total Training Rows", _lang),
        "value": f"{len(raw):,}",
        "caption": "Processed + Staging",
    },
    {
        "icon": "calendar",
        "label": tr("Ngày dữ liệu gần nhất", "Latest Session Date", _lang),
        "value": raw["Date"].max().strftime("%d/%m/%Y"),
        "delta": tr("Sẵn sàng", "Ready", _lang),
        "delta_tone": "pos",
        "caption": tr("Đồng bộ SQLite", "SQLite synced", _lang),
        "variant": "mint",
    },
])

with st.expander(tr("Bổ sung dữ liệu mới (CSV/XLSX vào staging dùng chung)", "Append new market data (CSV/XLSX to staging)", _lang), expanded=False, icon=":material/upload_file:"):
    st.caption(
        tr(
            "File gốc được lưu nguyên bản tại data/raw/, kiểm định schema/OHLC chuẩn trước khi hợp nhất vào data/staging/.",
            "Raw file is archived under data/raw/ and schema/OHLC-validated before merging into data/staging/.",
            _lang,
        )
    )
    upload = st.file_uploader(tr("Thêm lịch sử giao dịch", "Upload historical prices", _lang), type=["csv", "xlsx"], key="phase2_upload")
    if upload is not None:
        try:
            content = upload.getvalue()
            uploaded_df = read_stock_file(upload.name, content)
            mapping = suggest_column_mapping(uploaded_df.columns)
            validation = validate_stock_frame(uploaded_df, mapping)
            if not validation.is_valid:
                st.error(
                    tr(
                        "File chưa đạt kiểm tra bắt buộc (hãy dùng trang Dữ liệu để ánh xạ thủ công nếu tên cột khác chuẩn):",
                        "Validation failed (use the Data page to map custom column headers manually):",
                        _lang,
                    )
                )
                for err in validation.errors:
                    st.markdown(f"- {err}")
            else:
                save_original_file(upload.name, content, PROJECT_ROOT)
                total_staged = merge_staging(validation.data)
                clear_data_caches()
                raw = load_processed_cached()
                raw["Date"] = pd.to_datetime(raw["Date"], errors="coerce")
                raw = raw.sort_values(["Ticker", "Date"])
                st.success(
                    tr(
                        f"Đã lưu bản gốc và hợp nhất {len(validation.data):,} dòng hợp lệ (tổng staging: {total_staged:,} dòng).",
                        f"Saved raw copy and merged {len(validation.data):,} valid rows (total staging: {total_staged:,} rows).",
                        _lang,
                    )
                )
        except (StockFileError, ValueError, OSError) as exc:
            st.error(tr(f"Không thể nạp file: {exc}", f"Failed to load file: {exc}", _lang))

tab_train, tab_backtest, tab_desk, tab_registry, tab_usd = st.tabs(
    [
        tr("Huấn luyện & Dự báo", "Train & Forecast", _lang),
        tr("Backtest chiến lược", "Strategy Backtest", _lang),
        tr("Giao dịch giả lập", "Paper Trading Desk", _lang),
        tr("Lịch sử mô hình", "Model Registry", _lang),
        "USD Simulator",
    ],
    on_change="rerun",
)

# ==============================================================================
# TAB 1: SUPERVISED TRAINING, CALIBRATION & NEXT-SESSION FORECAST
# ==============================================================================
if tab_train.open:
  with tab_train:
    with st.container(border=True):
        render_section_heading(
            tr("Cấu hình huấn luyện mô hình", "Model Training Setup", _lang),
            tr(
                "Chia Train / Validation nội bộ / Test theo Target_Next_Date để chống rò rỉ dữ liệu thời gian.",
                "Splits Train / Validation / Test chronologically by Target_Next_Date to prevent look-ahead leakage.",
                _lang,
            ),
        )
        task_options = (
            [
                "Hồi quy · Dự báo giá đóng cửa phiên kế tiếp",
                "Phân loại · Dự báo tăng/giảm phiên kế tiếp",
            ]
            if _lang == "vi"
            else [
                "Regression · Forecast Next-Session Close",
                "Classification · Predict Next-Session Direction",
            ]
        )
        task_label = st.segmented_control(
            tr("Bài toán dự báo", "Prediction task", _lang),
            task_options,
            default=task_options[0],
            selection_mode="single",
            key=f"phase2_task_radio_{_lang}",
        ) or task_options[0]
        task = "regression" if task_label == task_options[0] else "classification"

        opt1, opt2, opt3 = st.columns(3)
        fast_mode = opt1.checkbox(
            tr("Huấn luyện nhanh (~2–4 giây)", "Fast training (~2–4s)", _lang),
            value=True,
            key="phase2_fast_mode_checkbox",
            help=tr(
                "Tối ưu cây quyết định & dùng 18.000 dòng gần nhất để huấn luyện cực nhanh mà vẫn chia Train/Val/Test chuẩn thời gian.",
                "Uses compact tree settings and latest 18,000 rows for ultra-fast chronological training.",
                _lang,
            ),
        )
        tune = opt2.checkbox(
            tr("Tối ưu Random Forest (GridSearchCV)", "Tune Random Forest (GridSearchCV)", _lang),
            value=False,
            key="phase2_tune_checkbox",
        )
        calibrate = False
        if task == "classification":
            calibrate = opt3.checkbox(
                tr("Hiệu chỉnh xác suất Platt", "Platt probability calibration", _lang),
                value=True,
                key="phase2_calibrate_checkbox",
                help=tr(
                    "Hiệu chỉnh xác suất dự báo tăng bằng Platt Scaling trên Validation để sát thực tế hơn.",
                    "Calibrates upward probabilities with Platt Scaling on Validation split.",
                    _lang,
                ),
            )

        if st.button(
            tr("Huấn luyện & Phân tích ngay", "Train & Analyze Now", _lang),
            icon=":material/model_training:",
            type="primary",
            width="stretch",
            key="phase2_train_btn",
        ):
            try:
                with st.spinner(
                    tr(
                        "Đang tạo 19 đặc trưng, huấn luyện các mô hình và tính tỷ lệ Thắng/Thua...",
                        "Building 19 features, training models, and computing Win/Loss rates...",
                        _lang,
                    )
                ):
                    result = run_experiments(raw, task, tune=tune, calibrate=calibrate, fast_mode=fast_mode)
                st.session_state[f"phase2_{task}"] = result
                if task == "classification":
                    st.session_state.pop("phase2_backtest", None)
                sel_metric = result["metadata"].get("selection_metric", "Validation")
                sec_took = result["metadata"].get("training_seconds", "—")
                wl_top = result.get("win_loss") or {}
                wl_msg = (
                    tr(
                        f" · Tỷ lệ Thắng {wl_top['win_rate_pct']:.1f}% / Thua {wl_top['loss_rate_pct']:.1f}%",
                        f" · Win {wl_top['win_rate_pct']:.1f}% / Loss {wl_top['loss_rate_pct']:.1f}%",
                        _lang,
                    )
                    if wl_top.get("has_data")
                    else ""
                )
                run_id = result["metadata"].get("registry_run_id")
                run_tag = tr(f" · Run #{run_id}", f" · Run #{run_id}", _lang) if run_id else ""
                st.success(
                    tr(
                        f"Hoàn tất trong **{sec_took}s**! Mô hình tốt nhất ({sel_metric}): **{result['best_name']}**{wl_msg}{run_tag}.",
                        f"Completed in **{sec_took}s**! Best model ({sel_metric}): **{result['best_name']}**{wl_msg}{run_tag}.",
                        _lang,
                    )
                )
            except Exception as exc:
                st.exception(exc)

    result = st.session_state.get(f"phase2_{task}")
    if result is None and (MODEL_DIR / f"{task}_metrics.csv").exists():
        try:
            saved_metrics = pd.read_csv(MODEL_DIR / f"{task}_metrics.csv")
            st.space("small")
            with st.container(border=True):
                render_section_heading(
                    tr("Kết quả từ artifacts đã lưu", "Saved Artifact Metrics", _lang),
                    tr("Hiển thị lần huấn luyện gần nhất trên đĩa (chưa chạy lại trong phiên hiện tại).", "Displaying latest saved training artifacts on disk.", _lang),
                )
                st.dataframe(
                    saved_metrics,
                    width="stretch",
                    hide_index=True,
                    alt=tr("Bảng chỉ số đánh giá các mô hình đã lưu từ lần huấn luyện trước", "Saved model evaluation metrics table", _lang),
                )
            pred_path = MODEL_DIR / f"{task}_predictions.csv"
            imp_path = MODEL_DIR / f"{task}_feature_importance.csv"
            if pred_path.exists():
                saved_pred = pd.read_csv(pred_path)
                st.space("small")
                with st.container(border=True):
                    render_section_heading(
                        tr("Kiểm thử ngoài mẫu đã lưu", "Saved Out-of-Sample Predictions", _lang),
                        tr("Đối chiếu dự báo và thực tế trên tập Test.", "Compare predictions vs actual outcomes on the Test split.", _lang),
                    )
                    model_names = sorted(saved_pred["Model"].dropna().unique())
                    saved_model = st.selectbox(
                        tr("Mô hình trong artifacts", "Artifact model", _lang), model_names, key=f"saved_model_{task}"
                    )
                    saved_view = saved_pred[saved_pred["Model"].eq(saved_model)].copy()
                    if task == "regression" and {"Target_Next_Close", "Prediction"}.issubset(saved_view.columns):
                        saved_tickers = sorted(saved_view["Ticker"].dropna().astype(str).unique())
                        saved_ticker = st.selectbox(
                            tr("Chọn mã xem Actual vs Predicted", "Select ticker (Actual vs Predicted)", _lang), saved_tickers, key="saved_reg_ticker"
                        )
                        tv = saved_view[saved_view["Ticker"].astype(str).eq(saved_ticker)].sort_values(
                            "Target_Next_Date"
                        )
                        render_echarts_line(
                            tv,
                            x_col="Target_Next_Date",
                            y_series=[
                                {"col": "Target_Next_Close", "name": tr("Thực tế (Close)", "Actual (Close)", _lang), "color": "#18181B", "width": 2.2},
                                {"col": "Prediction", "name": f"Dự báo ({saved_model})", "color": "#F15A29", "width": 2.2, "dashed": True},
                            ],
                            height=360,
                            show_legend=True,
                            title=f"Actual vs Predicted Close · {saved_ticker}",
                            value_formatter="%,.2f",
                            alt=f"So sánh giá đóng cửa thực tế và dự báo của mã {saved_ticker}",
                            key=f"saved_avp_{saved_ticker}_{saved_model}",
                        )
                    elif task == "classification" and {"Target_Direction", "Prediction"}.issubset(
                        saved_view.columns
                    ):
                        cm = confusion_matrix(
                            saved_view["Target_Direction"].astype(int),
                            saved_view["Prediction"].astype(int),
                            labels=[0, 1],
                        )
                        render_echarts_heatmap(
                            cm,
                            x_labels=["Dự báo giảm/đi ngang", "Dự báo tăng"],
                            y_labels=["Thực tế giảm/đi ngang", "Thực tế tăng"],
                            colors=["#FFF4F0", "#FF8A65", "#F15A29", "#18181B"],
                            decimals=0,
                            title=f"Confusion Matrix · {saved_model}",
                            height=340,
                            alt=f"Ma trận nhầm lẫn của mô hình {saved_model}",
                            key=f"saved_cm_{saved_model}",
                        )
            if imp_path.exists():
                st.space("small")
                with st.container(border=True):
                    render_section_heading("Độ quan trọng của đặc trưng (Feature Importance)")
                    saved_imp = pd.read_csv(imp_path).head(18).sort_values("Importance")
                    render_echarts_bar(
                        saved_imp,
                        category_col="Feature",
                        value_col="Importance",
                        horizontal=True,
                        colors="#F15A29",
                        height=max(400, 60 + 22 * len(saved_imp)),
                        x_title="Importance",
                        value_name="Importance",
                        value_formatter="%.4f",
                        alt="Biểu đồ thanh ngang mức độ quan trọng của các đặc trưng đầu vào",
                        key=f"saved_feat_imp_{task}",
                    )
        except Exception as exc:
            st.warning(f"Không thể đọc artifacts cũ: {exc}")

    if result:
        metrics = result["metrics"].copy()
        meta = result["metadata"]
        test_start_label = meta.get("test_start_target_date") or meta.get("test_start", "N/A")
        sel_metric = meta.get("selection_metric", "Validation")
        cal_text = " · Platt Calibration: Bật" if meta.get("calibrated") else ""
        wl = result.get("win_loss") or summarize_win_loss_metrics(
            result.get("predictions", pd.DataFrame()), best_name=result["best_name"], task=task
        )

        # Post-training Win/Loss % Analysis Panel
        if wl.get("has_data"):
            st.space("small")
            with st.container(border=True):
                sec_info = f" ({meta.get('training_seconds')}s)" if meta.get("training_seconds") is not None else ""
                render_section_heading(
                    tr(
                        f"Phân tích sau huấn luyện & Tỷ lệ Thắng / Thua · {result['best_name']}{sec_info}",
                        f"Post-Training Analysis & Win/Loss Breakdown · {result['best_name']}{sec_info}",
                        _lang,
                    ),
                    tr(
                        f"Đánh giá trên {wl['total_cases']:,} dự báo ngoài mẫu (từ {test_start_label}). Thắng = dự báo đúng xu hướng thực tế phiên kế.",
                        f"Evaluated on {wl['total_cases']:,} out-of-sample Test predictions (from {test_start_label}). Win = correct next-session direction.",
                        _lang,
                    ),
                )
                pf_str = f"PF {wl['profit_factor']:.2f}" if wl.get("profit_factor") is not None else "PF —"
                render_kpi_grid([
                    {
                        "icon": "trending",
                        "label": tr("Tỷ lệ Thắng (Đúng hướng)", "Win Rate (Correct)", _lang),
                        "value": f"{wl['win_rate_pct']:.1f}%",
                        "delta": tr(f"{wl['win_count']:,} / {wl['total_cases']:,} phiên", f"{wl['win_count']:,} / {wl['total_cases']:,} sessions", _lang),
                        "delta_tone": "pos" if wl["win_rate_pct"] >= 50.0 else "neu",
                        "caption": tr("Tỷ lệ dự đoán chính xác xu hướng", "Correct directional calls", _lang),
                        "variant": "mint",
                    },
                    {
                        "icon": "trending",
                        "label": tr("Tỷ lệ Thua (Sai hướng)", "Loss Rate (Incorrect)", _lang),
                        "value": f"{wl['loss_rate_pct']:.1f}%",
                        "delta": tr(f"{wl['loss_count']:,} / {wl['total_cases']:,} phiên", f"{wl['loss_count']:,} / {wl['total_cases']:,} sessions", _lang),
                        "delta_tone": "neg" if wl["loss_rate_pct"] > 50.0 else "neu",
                        "caption": tr("Tổng Thắng + Thua = 100%", "Win + Loss = 100%", _lang),
                    },
                    {
                        "icon": "activity",
                        "label": tr("Thắng riêng lệnh báo TĂNG", "Win Rate on BUY Signals", _lang),
                        "value": f"{wl['buy_win_rate_pct']:.1f}%",
                        "delta": tr(f"{wl['buy_win_count']:,} thắng / {wl['buy_signals']:,} lệnh", f"{wl['buy_win_count']:,} wins / {wl['buy_signals']:,} buys", _lang),
                        "delta_tone": "pos" if wl["buy_win_rate_pct"] >= 50.0 else "neu",
                        "caption": tr(f"Lệnh Tăng sai: {wl['buy_loss_rate_pct']:.1f}%", f"Losing buys: {wl['buy_loss_rate_pct']:.1f}%", _lang),
                    },
                    {
                        "icon": "sparkles",
                        "label": tr("Biên độ TB Thắng / Thua", "Avg Win vs Loss Return", _lang),
                        "value": f"+{wl['avg_win_return_pct']:.2f}% / -{wl['avg_loss_return_pct']:.2f}%",
                        "delta": f"{pf_str} · Exp {wl['expectancy_pct']:+.2f}%",
                        "delta_tone": "pos" if wl["expectancy_pct"] > 0 else "neg",
                        "caption": tr("Trước phí, thuế & độ trễ T+2", "Before fees, tax & T+2 lock", _lang),
                    },
                ])

                c_donut, c_analysis = st.columns([1.0, 1.55], gap="large")
                with c_donut:
                    render_echarts_donut(
                        [
                            tr(f"Thắng ({wl['win_rate_pct']:.1f}%)", f"Win ({wl['win_rate_pct']:.1f}%)", _lang),
                            tr(f"Thua ({wl['loss_rate_pct']:.1f}%)", f"Loss ({wl['loss_rate_pct']:.1f}%)", _lang),
                        ],
                        [float(wl["win_count"]), float(wl["loss_count"])],
                        colors=("#10B981", "#EF4444"),
                        height=265,
                        alt=tr("Biểu đồ tròn tỷ lệ Thắng và Thua của mô hình sau huấn luyện", "Post-training Win vs Loss percentage donut chart", _lang),
                        key=f"live_wl_donut_{task}",
                    )
                with c_analysis:
                    # Auto-generated grounded interpretation
                    best_m_row = metrics.loc[metrics["Model"].eq(result["best_name"])].iloc[0]
                    gap_col = "Generalization_Gap_RMSE" if task == "regression" else "Generalization_Gap_F1"
                    gap_val = float(best_m_row[gap_col]) if gap_col in best_m_row and pd.notna(best_m_row[gap_col]) else 0.0
                    naive_rows = [b for b in wl.get("model_breakdown", []) if str(b["model"]).startswith("Naive")]
                    best_naive_wr = max((float(b["win_rate_pct"]) for b in naive_rows), default=50.0)
                    vs_naive = wl["win_rate_pct"] - best_naive_wr
                    overfit_vi = (
                        "Mức chênh lệch Train-Test nhỏ → mô hình khái quát khá ổn, ít quá khớp (overfitting)."
                        if abs(gap_val) < 0.08
                        else "Có dấu hiệu chênh lệch Train-Test khá rõ → nên thận trọng với khả năng quá khớp (overfitting)."
                    )
                    overfit_en = (
                        "Small Train-Test gap → low overfitting risk."
                        if abs(gap_val) < 0.08
                        else "Noticeable Train-Test gap → monitor potential overfitting."
                    )
                    if _lang == "vi":
                        st.markdown(
                            f"""
**Nhận định kết quả sau huấn luyện:**
- **Hiệu quả dự đoán xu hướng:** Mô hình **{result['best_name']}** đạt **tỷ lệ Thắng {wl['win_rate_pct']:.1f}%** (`{wl['win_count']:,}` phiên đúng) và **tỷ lệ Thua {wl['loss_rate_pct']:.1f}%** (`{wl['loss_count']:,}` phiên sai) trên `{wl['total_cases']:,}` mẫu Test ngoài thời gian.
- **So với mốc cơ sở (Baseline):** Tỷ lệ thắng chênh **`{vs_naive:+.1f}%`** so với dự đoán ngây thơ tốt nhất (`{best_naive_wr:.1f}%`). Với riêng tín hiệu báo **TĂNG**, tỷ lệ thắng là **`{wl['buy_win_rate_pct']:.1f}%`** (`{wl['buy_win_count']:,}/{wl['buy_signals']:,}` lệnh).
- **Biên độ lãi/lỗ & độ ổn định:** Trung bình mỗi phiên thắng ăn **`+{wl['avg_win_return_pct']:.2f}%`**, mỗi phiên thua mất **`-{wl['avg_loss_return_pct']:.2f}%`** (kỳ vọng trước phí `{wl['expectancy_pct']:+.2f}%`/phiên). {overfit_vi}
- **Bước kiểm chứng tiếp theo:** Chuyển sang tab **Backtest chiến lược** ở trên để mô phỏng lệnh thật với quy tắc HOSE (khớp `Open[t+1]`, lô `100` cp, khóa `T+2.5`, thuế bán `0.1%`).
"""
                        )
                    else:
                        st.markdown(
                            f"""
**Post-Training Diagnostic Summary:**
- **Directional Hit Rate:** **{result['best_name']}** achieved a **{wl['win_rate_pct']:.1f}% Win Rate** (`{wl['win_count']:,}` hits) and **{wl['loss_rate_pct']:.1f}% Loss Rate** (`{wl['loss_count']:,}` misses) across `{wl['total_cases']:,}` out-of-sample Test cases.
- **Vs. Baseline:** Win rate delta vs. strongest Naive baseline (`{best_naive_wr:.1f}%`) is **`{vs_naive:+.1f}%`**. Among **BUY** signals alone, win rate is **`{wl['buy_win_rate_pct']:.1f}%`** (`{wl['buy_win_count']:,}/{wl['buy_signals']:,}`).
- **Return Asymmetry & Fit:** Average win `+{wl['avg_win_return_pct']:.2f}%` vs. average loss `-{wl['avg_loss_return_pct']:.2f}%` (pre-cost expectancy `{wl['expectancy_pct']:+.2f}%`). {overfit_en}
- **Next Step:** Open **Strategy Backtest** to validate after HOSE `Open[t+1]` execution, `100`-share lots, `T+2.5` lock & `0.1%` sell tax.
"""
                        )

                if wl.get("model_breakdown"):
                    bd_df = pd.DataFrame(wl["model_breakdown"])[
                        ["model", "win_rate_pct", "loss_rate_pct", "buy_win_rate_pct", "buy_signals", "expectancy_pct"]
                    ].rename(
                        columns={
                            "model": tr("Mô hình", "Model", _lang),
                            "win_rate_pct": tr("Thắng (%)", "Win (%)", _lang),
                            "loss_rate_pct": tr("Thua (%)", "Loss (%)", _lang),
                            "buy_win_rate_pct": tr("Thắng MUA (%)", "Buy Win (%)", _lang),
                            "buy_signals": tr("Số lệnh MUA", "Buy Signals", _lang),
                            "expectancy_pct": tr("Kỳ vọng (%/phiên)", "Expectancy (%)", _lang),
                        }
                    )
                    st.dataframe(
                        bd_df,
                        hide_index=True,
                        width="stretch",
                        alt=tr("Bảng so sánh tỷ lệ Thắng và Thua giữa các mô hình sau huấn luyện", "Win and Loss percentage comparison across trained models", _lang),
                    )

        st.space("small")
        with st.container(border=True):
            render_section_heading(
                "So sánh hiệu năng mô hình",
                f"Train: {meta['train_rows']:,} · Test: {meta['test_rows']:,} · "
                f"Bắt đầu Test: {test_start_label} · Tốt nhất ({sel_metric}): {result['best_name']}{cal_text}",
            )
            st.dataframe(
                metrics,
                width="stretch",
                hide_index=True,
                alt="Bảng so sánh các chỉ số đánh giá mô hình trên tập Train, Validation và Test",
            )

            if task == "regression":
                c_left, c_right = st.columns(2, gap="large")
                with c_left:
                    render_echarts_bar(
                        metrics,
                        category_col="Model",
                        value_col="Test_RMSE",
                        colors=["#F15A29", "#18181B", "#10B981", "#6366F1"],
                        height=340,
                        title="RMSE trên tập Test (càng thấp càng tốt)",
                        value_name="Test RMSE",
                        value_formatter="%.4f",
                        alt="So sánh chỉ số Test RMSE giữa các mô hình hồi quy",
                        key="live_reg_rmse",
                    )
                with c_right:
                    gap_cols = [c for c in ["Train_RMSE", "Val_RMSE", "Test_RMSE"] if c in metrics.columns]
                    render_echarts_grouped_bar(
                        metrics,
                        category_col="Model",
                        value_cols=gap_cols,
                        colors=["#F15A29", "#18181B", "#10B981"],
                        height=340,
                        title="Chênh lệch Train / Validation / Test RMSE",
                        alt="So sánh RMSE giữa ba tập Train, Validation và Test để kiểm tra overfitting",
                        key="live_reg_gap",
                    )
            else:
                render_echarts_bar(
                    metrics,
                    category_col="Model",
                    value_col="Test_F1",
                    colors=["#F15A29", "#18181B", "#10B981", "#6366F1"],
                    height=340,
                    title="F1-score trên tập Test",
                    value_name="Test F1",
                    value_formatter="%.4f",
                    alt="So sánh F1-score trên tập Test giữa các mô hình phân loại",
                    key="live_clf_f1",
                )

                selected_eval = st.selectbox(
                    "Mô hình xem Confusion Matrix, ROC & Reliability",
                    sorted(result["predictions"]["Model"].unique()),
                    key=f"eval_model_{task}",
                )
                eval_rows = result["predictions"].loc[
                    result["predictions"]["Model"].eq(selected_eval)
                ].copy()

                c_cm, c_roc = st.columns(2, gap="large")
                with c_cm:
                    cm = confusion_matrix(
                        eval_rows["Target_Direction"].astype(int),
                        eval_rows["Prediction"].astype(int),
                        labels=[0, 1],
                    )
                    render_echarts_heatmap(
                        cm,
                        x_labels=["Dự báo giảm/đi ngang", "Dự báo tăng"],
                        y_labels=["Thực tế giảm/đi ngang", "Thực tế tăng"],
                        colors=["#FFF4F0", "#FF8A65", "#F15A29", "#18181B"],
                        decimals=0,
                        title=f"Confusion Matrix · {selected_eval}",
                        height=340,
                        alt=f"Ma trận nhầm lẫn của mô hình {selected_eval}",
                        key=f"live_cm_{selected_eval}",
                    )
                with c_roc:
                    if (
                        "Probability_Up" in eval_rows
                        and eval_rows["Probability_Up"].notna().all()
                        and eval_rows["Target_Direction"].nunique() == 2
                    ):
                        fpr, tpr, _ = roc_curve(
                            eval_rows["Target_Direction"].astype(int), eval_rows["Probability_Up"]
                        )
                        render_echarts_xy_lines(
                            [
                                {"name": "ROC", "x": np.round(fpr, 4), "y": np.round(tpr, 4), "color": "#10B981", "width": 2.4},
                                {"name": "Ngẫu nhiên", "x": [0.0, 1.0], "y": [0.0, 1.0], "color": "#A1A1AA", "dashed": True, "width": 1.6},
                            ],
                            height=340,
                            title=f"ROC Curve · {selected_eval}",
                            x_title="False Positive Rate",
                            y_title="True Positive Rate",
                            x_min=0.0,
                            x_max=1.0,
                            y_min=0.0,
                            y_max=1.0,
                            alt=f"Đường cong ROC của mô hình {selected_eval}",
                            key=f"live_roc_{selected_eval}",
                        )

                if (
                    "Probability_Up" in eval_rows
                    and eval_rows["Probability_Up"].notna().all()
                    and eval_rows["Target_Direction"].nunique() == 2
                ):
                    cal_df = compute_calibration_curve(
                        eval_rows["Target_Direction"], eval_rows["Probability_Up"], n_bins=10
                    )
                    if not cal_df.empty:
                        render_echarts_xy_lines(
                            [
                                {
                                    "name": selected_eval,
                                    "x": np.round(cal_df["Bin_Pred_Mean"].to_numpy(), 4),
                                    "y": np.round(cal_df["Bin_True_Rate"].to_numpy(), 4),
                                    "color": "#14151A",
                                    "marker_color": "#10B981",
                                    "show_symbol": True,
                                    "symbol_size": 8,
                                    "width": 2.2,
                                },
                                {
                                    "name": "Hiệu chỉnh hoàn hảo",
                                    "x": [0.0, 1.0],
                                    "y": [0.0, 1.0],
                                    "color": "#A1A1AA",
                                    "dashed": True,
                                    "width": 1.6,
                                },
                            ],
                            height=340,
                            title=f"Reliability Diagram · {selected_eval}",
                            x_title="Xác suất dự báo trung bình",
                            y_title="Tần suất tăng thực tế",
                            x_min=0.0,
                            x_max=1.0,
                            y_min=0.0,
                            y_max=1.0,
                            alt=f"Biểu đồ hiệu chỉnh xác suất Reliability Diagram của {selected_eval}",
                            key=f"live_cal_{selected_eval}",
                        )

            if result["importance"] is not None:
                imp = result["importance"].head(18).sort_values("Importance")
                render_echarts_bar(
                    imp,
                    category_col="Feature",
                    value_col="Importance",
                    horizontal=True,
                    colors="#F15A29",
                    height=max(400, 60 + 22 * len(imp)),
                    title="Feature Importance · Random Forest",
                    x_title="Importance",
                    value_name="Importance",
                    value_formatter="%.4f",
                    alt="Biểu đồ thanh ngang mức độ quan trọng của các đặc trưng từ Random Forest",
                    key=f"live_feat_imp_{task}",
                )

            st.download_button(
                "Tải bảng kết quả CSV",
                metrics.to_csv(index=False).encode("utf-8-sig"),
                file_name=f"{task}_metrics.csv",
                mime="text/csv",
                icon=":material/download:",
            )

        st.space("small")
        with st.container(border=True):
            render_section_heading("Kiểm thử ngoài mẫu · 20 phiên gần nhất")
            pred = result["predictions"].copy()
            dates = sorted(pred["Date"].unique())
            recent = set(dates[-20:])
            last20 = pred[pred["Date"].isin(recent)].copy()
            model_choice = st.selectbox(
                "Mô hình xem chi tiết", sorted(last20["Model"].unique()), key=f"pred_model_{task}"
            )
            view = last20[last20["Model"].eq(model_choice)].copy()
            if task == "regression":
                view["Sai số tuyệt đối"] = (view["Prediction"] - view["Target_Next_Close"]).abs()
                st.metric("MAE trên 20 phiên gần nhất", f"{view['Sai số tuyệt đối'].mean():.4f}")
                st.dataframe(
                    view[["Date", "Target_Next_Date", "Ticker", "Target_Next_Close", "Prediction", "Sai số tuyệt đối"]]
                    .sort_values(["Date", "Ticker"]),
                    width="stretch",
                    hide_index=True,
                    alt="Kết quả dự báo hồi quy 20 phiên gần nhất trên tập kiểm thử",
                )
            else:
                view["Đúng/Sai"] = np.where(
                    view["Prediction"].astype(int).eq(view["Target_Direction"].astype(int)), "Đúng", "Sai"
                )
                st.metric("Accuracy trên 20 phiên gần nhất", f"{(view['Đúng/Sai'] == 'Đúng').mean():.2%}")
                st.dataframe(
                    view[["Date", "Target_Next_Date", "Ticker", "Target_Direction", "Prediction", "Probability_Up", "Đúng/Sai"]]
                    .sort_values(["Date", "Ticker"]),
                    width="stretch",
                    hide_index=True,
                    alt="Kết quả dự báo phân loại 20 phiên gần nhất trên tập kiểm thử",
                )

            wf_df = walk_forward_backtest_summary(pred, task, model_name=model_choice)
            if not wf_df.empty:
                st.space("small")
                st.caption(f"Độ ổn định Walk-Forward theo từng tháng · {model_choice}:")
                st.dataframe(
                    wf_df,
                    hide_index=True,
                    width="stretch",
                    alt=f"Bảng đánh giá độ ổn định dự báo theo từng tháng của {model_choice}",
                )

        st.space("small")
        with st.container(border=True):
            render_section_heading(
                tr("Dự báo phiên kế tiếp", "Next-Session Forecast", _lang),
                tr("Suy luận từ mô hình tốt nhất đã lưu cho một mã cổ phiếu cụ thể.", "Run inference with the best saved model for a specific ticker.", _lang),
            )
            model_path = MODEL_DIR / f"{task}_best.joblib"
            if model_path.exists():
                tickers = sorted(raw["Ticker"].dropna().astype(str).unique())
                f1, f2 = st.columns([1.4, 1], vertical_alignment="bottom")
                ticker = f1.selectbox(tr("Mã cổ phiếu", "Ticker", _lang), tickers, key=f"forecast_ticker_{task}")
                if f2.button(
                    tr("Dự báo phiên tiếp theo", "Forecast next session", _lang),
                    icon=":material/auto_awesome:",
                    type="primary",
                    width="stretch",
                    key=f"forecast_btn_{task}",
                ):
                    try:
                        latest_dates = sorted(raw["Date"].dropna().unique())[-60:]
                        recent_panel = raw[raw["Date"].isin(latest_dates)]
                        forecast = predict_new_rows(recent_panel, task, ticker=ticker)
                        if forecast.empty:
                            st.warning(tr("Chưa đủ lịch sử để tạo đặc trưng (cần ít nhất 20 phiên hợp lệ).", "Need at least 20 valid sessions to compute features.", _lang))
                        else:
                            latest = forecast.sort_values("Date").iloc[-1]
                            if task == "regression":
                                st.metric(
                                    tr(f"Giá đóng cửa dự báo phiên sau · {ticker}", f"Predicted Next Close · {ticker}", _lang),
                                    f"{latest['Prediction']:,.2f}",
                                    delta=f"{latest['Predicted_Return']:+.2%}",
                                )
                            else:
                                if "Probability_Up" in latest and pd.notna(latest["Probability_Up"]):
                                    prob_up = float(latest["Probability_Up"])
                                    st.metric(
                                        tr(f"Xác suất tăng phiên sau · {ticker}", f"Next-Session Up Prob · {ticker}", _lang),
                                        f"{prob_up:.1%}",
                                        delta=tr("Tăng", "Up", _lang) if prob_up >= 0.5 else tr("Giảm/đi ngang", "Down/Flat", _lang),
                                    )
                                else:
                                    direction = tr("Tăng", "Up", _lang) if int(latest["Prediction"]) == 1 else tr("Giảm/đi ngang", "Down/Flat", _lang)
                                    st.metric(tr(f"Hướng dự báo phiên sau · {ticker}", f"Predicted Direction · {ticker}", _lang), direction)
                            st.caption(
                                tr(
                                    f"Dựa trên dữ liệu đến {latest['Date']:%d/%m/%Y}. Đây là dự báo mô hình, không phải khuyến nghị đầu tư.",
                                    f"Based on data through {latest['Date']:%Y-%m-%d}. Model forecast for research only, not financial advice.",
                                    _lang,
                                )
                            )
                    except Exception as exc:
                        st.error(tr(f"Không thể dự báo: {exc}", f"Forecast failed: {exc}", _lang))
            else:
                st.caption(tr("Huấn luyện mô hình ở phần trên trước khi sử dụng chức năng dự báo phiên kế tiếp.", "Train a model above before running next-session inference.", _lang))

            if model_path.exists():
                st.divider()
                render_section_heading(
                    tr("Bộ lọc tín hiệu toàn rổ 43 mã (Signal Screener)", "43-Stock Universe Signal Screener", _lang),
                    tr("Chạy suy luận phiên kế tiếp cho toàn bộ mã để tìm cơ hội nổi bật kèm biên độ Trần/Sàn HOSE.", "Score next-session outlook across all 43 HOSE tickers alongside Ceiling/Floor limits.", _lang),
                )
                if st.button(
                    tr("Quét tín hiệu toàn bộ 43 mã", "Scan all 43 HOSE tickers", _lang),
                    icon=":material/radar:",
                    key=f"screener_btn_{task}",
                ):
                    try:
                        latest_dates = sorted(raw["Date"].dropna().unique())[-60:]
                        recent_panel = raw[raw["Date"].isin(latest_dates)]
                        all_fc = predict_new_rows(recent_panel, task)
                        if all_fc.empty:
                            st.warning(tr("Chưa đủ lịch sử (20 phiên) để quét tín hiệu.", "Need 20 sessions to scan signals.", _lang))
                        else:
                            latest_fc = all_fc.sort_values("Date").groupby("Ticker", as_index=False).last()
                            board_snap = build_market_board_snapshot_cached()
                            board_cols = [c for c in ["Mã CP", "Đóng cửa", "Sàn (-7%)", "Trần (+7%)", "RSI(14)", "GTGD (Tỷ)"] if c in board_snap.columns]
                            merged_fc = latest_fc.merge(board_snap[board_cols], left_on="Ticker", right_on="Mã CP", how="left")
                            if task == "classification" and "Probability_Up" in merged_fc.columns:
                                merged_fc = merged_fc.sort_values("Probability_Up", ascending=False)
                                show_cols = ["Ticker", "Date", "Đóng cửa", "Sàn (-7%)", "Trần (+7%)", "Probability_Up", "Prediction", "RSI(14)", "GTGD (Tỷ)"]
                            else:
                                merged_fc["Giá dự báo (VND)"] = (merged_fc["Prediction"] * BOARD_MULTIPLIER).round(0)
                                merged_fc = merged_fc.sort_values("Predicted_Return", ascending=False)
                                show_cols = ["Ticker", "Date", "Đóng cửa", "Giá dự báo (VND)", "Predicted_Return", "Sàn (-7%)", "Trần (+7%)", "RSI(14)"]
                            show_cols = [c for c in show_cols if c in merged_fc.columns]
                            st.session_state[f"screener_df_{task}"] = merged_fc[show_cols].reset_index(drop=True)
                            consensus = build_live_forecast_board(recent_panel, price_multiplier=BOARD_MULTIPLIER)
                            if not consensus.empty:
                                st.session_state["screener_consensus_df"] = consensus
                    except Exception as exc:
                        st.error(tr(f"Không thể quét tín hiệu toàn rổ: {exc}", f"Screener error: {exc}", _lang))

                consensus_df = st.session_state.get("screener_consensus_df")
                if isinstance(consensus_df, pd.DataFrame) and not consensus_df.empty:
                    st.space("small")
                    st.caption(tr("Tín hiệu đồng thuận Hồi quy × Phân loại (Research Data 43 mã HOSE):", "Regression × Classification consensus signals (43 HOSE Research Data):", _lang))
                st.dataframe(
                    consensus_df,
                    hide_index=True,
                    width="stretch",
                    alt="Bảng tín hiệu đồng thuận kết hợp giữa mô hình hồi quy và phân loại trên Research Data",
                )

            screener_df = st.session_state.get(f"screener_df_{task}")
            if isinstance(screener_df, pd.DataFrame) and not screener_df.empty:
                st.dataframe(
                    screener_df,
                    hide_index=True,
                    width="stretch",
                    alt="Bảng xếp hạng tín hiệu dự báo phiên kế tiếp toàn rổ cổ phiếu HOSE",
                    column_config={
                        "Đóng cửa": st.column_config.NumberColumn(format="%,.0f"),
                        "Sàn (-7%)": st.column_config.NumberColumn(format="%,.0f"),
                        "Trần (+7%)": st.column_config.NumberColumn(format="%,.0f"),
                        "Giá dự báo (VND)": st.column_config.NumberColumn(format="%,.0f"),
                        "Probability_Up": st.column_config.ProgressColumn("Xác suất tăng", min_value=0.0, max_value=1.0, format="%.1%"),
                        "Predicted_Return": st.column_config.NumberColumn("Biến động dự báo", format="%+.2%"),
                        "RSI(14)": st.column_config.NumberColumn(format="%.1f"),
                        "GTGD (Tỷ)": st.column_config.NumberColumn(format="%,.2f"),
                    },
                )

# ==============================================================================
# TAB 2: HOSE REALISTIC BACKTEST ENGINE
# ==============================================================================
if tab_backtest.open:
  with tab_backtest:
    with st.container(border=True):
        render_section_heading(
            "Mô phỏng Backtest chiến lược Phân loại",
            "Hỗ trợ chế độ chuẩn sàn HOSE: khớp tại Open[t+1], lô 100 cp, khóa T+2, chặn trần/sàn ±7% và thuế bán 0.1%.",
        )
        clf_result = st.session_state.get("phase2_classification")
        saved_clf_pred_path = MODEL_DIR / "classification_predictions.csv"
        if not clf_result and saved_clf_pred_path.exists():
            try:
                saved_preds = pd.read_csv(saved_clf_pred_path)
                saved_preds["Date"] = pd.to_datetime(saved_preds["Date"], errors="coerce")
                sup_frame = make_supervised_frame(raw)
                clf_result = {
                    "predictions": saved_preds,
                    "test": sup_frame,
                    "from_saved_artifacts": True,
                }
                st.caption("Đang sử dụng kết quả dự báo tập Test đã lưu tại `artifacts/supervised/classification_predictions.csv`.")
            except Exception:
                clf_result = None

        if not clf_result:
            st.info(
                tr(
                    "Hãy chuyển sang tab **Huấn luyện & Dự báo**, chọn bài toán **Phân loại** và bấm **Huấn luyện và đánh giá** để chạy Backtest trên tập Test.",
                    "Go to **Train & Forecast**, select **Classification**, and click **Train & Evaluate** to run Test-set Backtesting.",
                    _lang,
                ),
                icon=":material/info:",
            )
        else:
            bt_options = (
                [
                    "Chuẩn sàn HOSE (Open t+1 · Lô 100 cp · T+2 · ±7% · Thuế 0.1%)",
                    "Nhanh (Close-to-Close · Tỷ trọng liên tục)",
                ]
                if _lang == "vi"
                else [
                    "HOSE Standard (Open t+1 · 100-lot · T+2 · ±7% · 0.1% Tax)",
                    "Fast (Close-to-Close · Continuous weights)",
                ]
            )
            bt_mode = st.segmented_control(
                tr("Chế độ mô phỏng khớp lệnh", "Execution simulation engine", _lang),
                bt_options,
                default=bt_options[0],
                selection_mode="single",
                key=f"bt_engine_mode_{_lang}",
            ) or bt_options[0]
            is_hose_mode = bt_mode == bt_options[0]

            c1, c2, c3, c4 = st.columns(4)
            threshold = c1.slider(tr("Ngưỡng xác suất tăng", "Upward probability threshold", _lang), 0.50, 0.90, 0.55, 0.01, key="bt_threshold")
            fee = c2.number_input(tr("Phí giao dịch (bps/chiều)", "Brokerage fee (bps/side)", _lang), 0.0, 100.0, 15.0, 1.0, key="bt_fee")
            slip = c3.number_input(tr("Trượt giá (bps)", "Slippage (bps)", _lang), 0.0, 100.0, 10.0, 1.0, key="bt_slip")
            sell_tax = c4.number_input(tr("Thuế bán HOSE (bps)", "HOSE sell tax (bps)", _lang), 0.0, 100.0, 10.0, 1.0, key="bt_tax")

            c5, c6, c7 = st.columns([1, 1, 1.6])
            max_pos = c5.slider(tr("Tỷ trọng tối đa / mã", "Max position weight", _lang), 0.05, 0.50, 0.15, 0.05, key="bt_max_pos")
            settlement_days = c6.number_input(
                tr("Khóa thanh toán T+N (phiên)", "Settlement lock T+N (sessions)", _lang), 0, 5, 2, 1, key="bt_settlement", disabled=not is_hose_mode
            )
            bt_models = [
                m for m in sorted(clf_result["predictions"]["Model"].unique()) if not m.startswith("Naive")
            ]
            selected_bt = c7.selectbox(tr("Mô hình dùng cho backtest", "Model for backtest", _lang), bt_models, key="paper_model")

            if st.button(
                tr("Chạy Backtest trên tập Test", "Run Test-Split Backtest", _lang),
                icon=":material/play_arrow:",
                type="primary",
                width="stretch",
                key="run_backtest_btn",
            ):
                try:
                    bt = clf_result["predictions"].loc[
                        clf_result["predictions"]["Model"].eq(selected_bt)
                    ].copy()
                    target_cols = [
                        col for col in ["Date", "Ticker", "Close", "Target_Next_Open", "Target_Next_Close", "Target_Next_Return"]
                        if col in clf_result["test"].columns
                    ]
                    bt = bt.merge(
                        clf_result["test"][target_cols],
                        on=["Date", "Ticker"],
                        how="inner",
                        validate="one_to_one",
                    )
                    if bt["Probability_Up"].isna().all():
                        st.warning("Mô hình này không cung cấp xác suất; hãy chọn mô hình khác.")
                    else:
                        if is_hose_mode:
                            daily, trade_log, bt_metrics = backtest_hose_realistic(
                                bt,
                                threshold=threshold,
                                fee_bps=fee,
                                slippage_bps=slip,
                                sell_tax_bps=sell_tax,
                                max_position=max_pos,
                                settlement_days=int(settlement_days),
                                price_multiplier=CAFEF_PRICE_MULTIPLIER,
                            )
                        else:
                            daily, bt_metrics = backtest_direction_signals(
                                bt,
                                threshold=threshold,
                                fee_bps=fee,
                                slippage_bps=slip,
                                max_position=max_pos,
                                sell_tax_bps=sell_tax,
                            )
                            trade_log = pd.DataFrame()

                        journal = bt[["Date", "Ticker", "Prediction", "Probability_Up"]].copy()
                        journal = journal.rename(columns={"Prediction": "Signal"})
                        journal["Model"] = selected_bt
                        st.session_state["phase2_backtest"] = {
                            "model": selected_bt,
                            "is_hose": is_hose_mode,
                            "daily": daily,
                            "trades": trade_log,
                            "metrics": bt_metrics,
                            "journal": journal,
                            "bt_frame": bt,
                            "fee": fee,
                            "slip": slip,
                            "sell_tax": sell_tax,
                        }
                except Exception as exc:
                    st.error(f"Backtest chưa chạy được: {exc}")

    bt_state = st.session_state.get("phase2_backtest")
    if bt_state:
        daily = bt_state["daily"]
        bt_metrics = bt_state["metrics"]
        trades_df = bt_state["trades"]
        mode_label = "Chuẩn sàn HOSE (Open t+1)" if bt_state["is_hose"] else "Close-to-Close"

        st.space("small")
        render_kpi_grid([
            {
                "icon": "trending",
                "label": tr("Lợi nhuận chiến lược", "Strategy Return", _lang),
                "value": f"{bt_metrics['total_return']:.2%}",
                "delta": f"Alpha {bt_metrics['excess_return']:+.2%}",
                "delta_tone": "pos" if bt_metrics["excess_return"] >= 0 else "neg",
                "caption": mode_label,
                "variant": "mint",
            },
            {
                "icon": "layers",
                "label": "Benchmark Buy & Hold",
                "value": f"{bt_metrics['benchmark_return']:.2%}",
                "caption": tr("Equal-Weight danh mục", "Equal-Weight universe", _lang),
            },
            {
                "icon": "activity",
                "label": "Sharpe Ratio",
                "value": f"{bt_metrics['sharpe_ratio']:.2f}" if pd.notna(bt_metrics["sharpe_ratio"]) else "N/A",
                "delta": f"PF {bt_metrics['profit_factor']:.2f}" if pd.notna(bt_metrics["profit_factor"]) else None,
                "delta_tone": "neu",
                "caption": f"Win rate {bt_metrics['win_rate_active_days']:.1%}" if pd.notna(bt_metrics["win_rate_active_days"]) else "",
            },
            {
                "icon": "wallet",
                "label": tr("Vốn cuối (từ 100tr)", "Ending Capital (from 100M)", _lang),
                "value": f"{bt_metrics['final_capital_vnd'] / 1e6:,.2f} {'tr' if _lang == 'vi' else 'M'}",
                "delta": f"MDD {bt_metrics['max_drawdown']:.2%}",
                "delta_tone": "neg",
                "caption": f"Turnover {bt_metrics['avg_daily_turnover']:.1%}",
            },
        ])

        if bt_state["is_hose"]:
            r3 = st.columns(5)
            r3[0].metric("Tổng lệnh khớp (Mua/Bán)", f"{bt_metrics['total_trades']:,} ({bt_metrics['buy_trades']}/{bt_metrics['sell_trades']})")
            r3[1].metric("Chặn T+N / Trần / Sàn", f"{bt_metrics['blocked_t_plus']} / {bt_metrics['blocked_ceiling']} / {bt_metrics['blocked_floor']}")
            r3[2].metric("Tổng phí môi giới", f"{bt_metrics['total_fees_vnd'] / 1e6:,.2f} tr VND")
            r3[3].metric("Tổng thuế bán 0.1%", f"{bt_metrics['total_tax_vnd'] / 1e6:,.2f} tr VND")
            sortino_val = bt_metrics.get("sortino_ratio")
            calmar_val = bt_metrics.get("calmar_ratio")
            r3[4].metric(
                "Sortino / Calmar",
                f"{sortino_val:.2f}" if pd.notna(sortino_val) else "N/A",
                delta=f"Calmar {calmar_val:.2f}" if pd.notna(calmar_val) else None,
            )

        with st.container(border=True):
            render_section_heading(
                f"Đường vốn mô phỏng · {bt_state['model']}",
                "Hiệu suất sau chi phí giao dịch so với Benchmark Buy & Hold.",
            )
            render_echarts_line(
                daily,
                x_col="Date",
                y_series=[
                    {
                        "col": "Equity",
                        "name": f"Chiến lược ({bt_state['model']})",
                        "color": "#F15A29",
                        "width": 2.5,
                        "area_color": "rgba(241, 90, 41, 0.14)",
                    },
                    {
                        "col": "Benchmark_Equity",
                        "name": "Benchmark Equal-Weight (Buy & Hold)",
                        "color": "#94A3B8",
                        "width": 1.8,
                        "dashed": True,
                    },
                ],
                height=340,
                show_legend=True,
                y_title="Hệ số vốn (bắt đầu = 1.0)",
                value_formatter="%.4f",
                alt="So sánh đường cong vốn chiến lược sau chi phí với Benchmark Buy and Hold",
                key="bt_equity_chart",
            )

            if "Drawdown" in daily.columns and not daily.empty:
                dd_view = daily[["Date", "Drawdown"]].copy()
                dd_view["Drawdown_Pct"] = dd_view["Drawdown"] * 100.0
                render_echarts_line(
                    dd_view,
                    x_col="Date",
                    y_series=[
                        {
                            "col": "Drawdown_Pct",
                            "name": "Drawdown (%)",
                            "color": "#DC2626",
                            "width": 1.8,
                            "area_color": "rgba(220, 38, 38, 0.14)",
                        }
                    ],
                    height=210,
                    show_legend=False,
                    y_title="Drawdown (%)",
                    value_formatter="%.2f",
                    alt="Biểu đồ mức sụt giảm từ đỉnh Drawdown của chiến lược trong giai đoạn backtest",
                    key="bt_drawdown_chart",
                )

            act1, act2 = st.columns(2)
            with act1:
                st.download_button(
                    "Tải nhật ký backtest CSV",
                    daily.to_csv(index=False).encode("utf-8-sig"),
                    "paper_backtest_daily.csv",
                    "text/csv",
                    icon=":material/download:",
                    width="stretch",
                )
            with act2:
                if st.button(
                    "Lưu tín hiệu vào nhật ký Paper Trading",
                    icon=":material/save:",
                    type="secondary",
                    width="stretch",
                    key="save_paper_journal_btn",
                ):
                    csv_count = append_paper_journal(bt_state["journal"], JOURNAL_PATH)
                    db_count = db.upsert_signals(bt_state["journal"], default_model=bt_state["model"])
                    st.success(
                        f"Đã lưu {csv_count:,} bản ghi CSV và {db_count:,} bản ghi SQLite (`paper_signals`). "
                        "Không có lệnh thật nào được gửi."
                    )

        if bt_state["is_hose"] and not trades_df.empty:
            with st.expander(f"Nhật ký từng lệnh khớp HOSE ({len(trades_df):,} lệnh)", expanded=False):
                st.dataframe(
                    trades_df.head(300),
                    width="stretch",
                    hide_index=True,
                    alt="Nhật ký chi tiết các lệnh mua bán khớp theo quy tắc HOSE trong backtest",
                )

        with st.expander("Xem chi tiết lợi suất theo ngày", expanded=False):
            st.dataframe(
                daily,
                width="stretch",
                hide_index=True,
                alt="Bảng chuỗi thời gian lợi suất và giá trị danh mục theo ngày",
            )

# ==============================================================================
# TAB 3: INTERACTIVE SQLITE PAPER TRADING PORTFOLIO & ORDER DESK
# ==============================================================================
if tab_desk.open:
  with tab_desk:
    positions_df, acct_summary = db.compute_positions(latest_prices_vnd)
    _prefs = st.session_state.get("user_prefs") or {}
    _cur = "USD" if str(_prefs.get("currency", "VND")).upper() == "USD" else "VND"
    _fx = get_active_fx_rate()
    _nav_val = (
        format_display_money(acct_summary["nav_vnd"], base_currency="VND", display_currency="USD", fx=_fx)
        if _cur == "USD"
        else f"{acct_summary['nav_vnd'] / 1e6:,.2f} tr"
    )
    _cash_val = (
        format_display_money(acct_summary["cash_vnd"], base_currency="VND", display_currency="USD", fx=_fx)
        if _cur == "USD"
        else f"{acct_summary['cash_vnd'] / 1e6:,.2f} tr"
    )
    _eq_val = (
        format_display_money(acct_summary["equity_value_vnd"], base_currency="VND", display_currency="USD", fx=_fx)
        if _cur == "USD"
        else f"{acct_summary['equity_value_vnd'] / 1e6:,.2f} tr"
    )
    _pnl_val = (
        format_display_money(acct_summary["total_pnl_vnd"], base_currency="VND", display_currency="USD", fx=_fx, signed=True)
        if _cur == "USD"
        else f"{acct_summary['total_pnl_vnd'] / 1e6:+,.2f} tr"
    )

    render_kpi_grid([
        {
            "icon": "wallet",
            "label": tr(f"Tổng tài sản ròng (NAV · {_cur})", f"Net Asset Value (NAV · {_cur})", _lang),
            "value": _nav_val,
            "delta": f"{acct_summary['total_return_pct']:+.2%}",
            "delta_tone": "pos" if acct_summary["total_return_pct"] >= 0 else "neg",
            "caption": tr(f"Quy đổi 1 USD={_fx.rate:,.0f} đ (Gốc VND)", f"Converted @ 1 USD={_fx.rate:,.0f} VND (Base VND)", _lang) if (_cur == "USD" and _fx.rate) else "VND · Mark-to-Market",
            "variant": "mint",
        },
        {
            "icon": "database",
            "label": tr(f"Tiền mặt khả dụng ({_cur})", f"Available Cash ({_cur})", _lang),
            "value": _cash_val,
            "caption": tr("Sẵn sàng đặt lệnh mua", "Ready for BUY orders", _lang),
        },
        {
            "icon": "layers",
            "label": tr(f"Giá trị cổ phiếu ({_cur})", f"Equity Value ({_cur})", _lang),
            "value": _eq_val,
            "caption": tr(f"{len(positions_df)} mã đang nắm giữ", f"{len(positions_df)} positions held", _lang),
        },
        {
            "icon": "trending",
            "label": tr(f"Tổng Lãi / Lỗ ({_cur})", f"Total P&L ({_cur})", _lang),
            "value": _pnl_val,
            "delta": tr(f"Đã chốt {acct_summary['realized_pnl_vnd'] / 1e6:+,.2f} tr đ", f"Realized {acct_summary['realized_pnl_vnd'] / 1e6:+,.2f}M VND", _lang),
            "delta_tone": "pos" if acct_summary["total_pnl_vnd"] >= 0 else "neg",
            "caption": tr("Giá khớp HOSE gốc vẫn tính theo VND", "HOSE execution prices remain natively VND", _lang),
        },
    ])

    left_desk, right_desk = st.columns([1.05, 1.5], gap="large")
    with left_desk:
        with st.container(border=True):
            render_section_heading(
                tr("Đặt lệnh giả lập HOSE (Lô 100 cp)", "HOSE Simulated Order Ticket (100-Lot)", _lang),
                tr("Kiểm tra biên độ Trần/Sàn ±7%, bước giá HOSE; phí 15 bps, thuế bán 10 bps.", "Enforces ±7% price band, tick size, 15 bps fee, and 10 bps sell tax.", _lang),
            )
            all_tickers = sorted(latest_prices_vnd.keys())
            order_ticker = st.selectbox(tr("Chọn mã giao dịch", "Select ticker", _lang), all_tickers, key="paper_order_ticker")
            ref_price_vnd = round_to_hose_tick(latest_prices_vnd.get(order_ticker, 20_000.0))
            floor_vnd, ceil_vnd = hose_price_bounds_vnd(ref_price_vnd)
            tick_vnd = hose_tick_size_vnd(ref_price_vnd)

            held_qty = 0
            if not positions_df.empty and order_ticker in set(positions_df["Ticker"]):
                held_qty = int(positions_df.loc[positions_df["Ticker"].eq(order_ticker), "Khối lượng"].iloc[0])

            max_buy_lots = int(acct_summary["cash_vnd"] // (ref_price_vnd * HOSE_LOT_SIZE * 1.0015)) if ref_price_vnd > 0 else 0
            max_buy_qty = max_buy_lots * HOSE_LOT_SIZE

            st.html(f"""
            <div style="display:flex;flex-wrap:wrap;gap:10px;align-items:center;background:var(--sv-soft);border:1px solid var(--sv-border);color:var(--sv-ink);border-radius:10px;padding:0.55rem 0.75rem;margin-bottom:0.65rem;font-size:0.78rem;">
              <span><b>Sàn:</b> <span style="color:#0891B2;font-weight:700;">{floor_vnd:,.0f}</span></span>
              <span><b>TC:</b> <span style="color:#CA8A04;font-weight:700;">{ref_price_vnd:,.0f}</span></span>
              <span><b>Trần:</b> <span style="color:#9333EA;font-weight:700;">{ceil_vnd:,.0f}</span></span>
              <span style="color:#D4D4DD;">|</span>
              <span><b>Bước giá:</b> {tick_vnd} đ</span>
              <span style="color:#D4D4DD;">|</span>
              <span><b>Sức mua:</b> {max_buy_qty:,} cp</span>
              <span><b>Đang giữ:</b> {held_qty:,} cp</span>
            </div>
            """)

            o_side = st.segmented_control(
                "Chiều lệnh",
                ["BUY", "SELL"],
                default="BUY",
                selection_mode="single",
                key="paper_order_side",
            ) or "BUY"

            qty_key = f"paper_qty_{order_ticker}"
            if qty_key not in st.session_state:
                st.session_state[qty_key] = HOSE_LOT_SIZE * 5

            alloc_opts = ["25% sức mua", "50% sức mua", "100% sức mua"] if o_side == "BUY" else ["50% đang giữ", "100% đang giữ"]
            quick_alloc = st.pills(
                "Chọn nhanh khối lượng",
                alloc_opts,
                selection_mode="single",
                key=f"paper_alloc_{order_ticker}_{o_side}",
            )
            if quick_alloc:
                if o_side == "BUY":
                    ratio = 0.25 if quick_alloc.startswith("25%") else (0.50 if quick_alloc.startswith("50%") else 1.0)
                    lots = max(1, int((max_buy_lots * ratio) // 1)) if max_buy_lots > 0 else 1
                    st.session_state[qty_key] = lots * HOSE_LOT_SIZE
                else:
                    ratio = 0.50 if quick_alloc.startswith("50%") else 1.0
                    lots = max(1, int(((held_qty // HOSE_LOT_SIZE) * ratio) // 1)) if held_qty >= HOSE_LOT_SIZE else 1
                    st.session_state[qty_key] = lots * HOSE_LOT_SIZE

            with st.form("paper_order_form", clear_on_submit=False):
                o_qty = st.number_input(
                    tr("Khối lượng (bội số 100 cp)", "Quantity (100-share lots)", _lang),
                    min_value=HOSE_LOT_SIZE,
                    max_value=1_000_000,
                    step=HOSE_LOT_SIZE,
                    key=qty_key,
                )
                o_price = st.number_input(
                    tr("Giá đặt giả định (VND)", "Simulated limit price (VND)", _lang),
                    min_value=float(tick_vnd),
                    value=float(ref_price_vnd),
                    step=float(tick_vnd),
                    key=f"paper_price_{order_ticker}",
                )
                enforce_band = st.checkbox(
                    tr(
                        f"Áp dụng biên độ HOSE ±7% ({floor_vnd:,.0f} – {ceil_vnd:,.0f} VND)",
                        f"Enforce HOSE ±7% band ({floor_vnd:,.0f} – {ceil_vnd:,.0f} VND)",
                        _lang,
                    ),
                    value=True,
                    key="paper_enforce_band",
                )
                o_note = st.text_input(tr("Ghi chú chiến lược", "Strategy note", _lang), value=tr("Tín hiệu mô hình nghiên cứu", "Research model signal", _lang))
                submitted = st.form_submit_button(
                    tr("Khớp lệnh giả lập", "Submit paper order", _lang),
                    icon=":material/check_circle:",
                    type="primary",
                    width="stretch",
                )

            if submitted:
                try:
                    if enforce_band and (float(o_price) < floor_vnd - 1e-6 or float(o_price) > ceil_vnd + 1e-6):
                        raise PaperTradingError(
                            f"Giá đặt {o_price:,.0f} VND nằm ngoài biên độ Trần/Sàn HOSE "
                            f"({floor_vnd:,.0f} – {ceil_vnd:,.0f} VND)."
                        )
                    order = db.place_order(
                        ticker=order_ticker,
                        side=o_side,
                        quantity=int(o_qty),
                        exec_price_vnd=float(o_price),
                        trade_date=latest_market_date,
                        fee_bps=15.0,
                        sell_tax_bps=10.0,
                        note=o_note,
                    )
                    st.success(
                        f"Đã ghi lệnh #{order['order_id']}: {order['side']} {order['quantity']:,} {order['ticker']} "
                        f"@ {order['exec_price_vnd']:,.0f} VND (Phí: {order['fee_vnd']:,.0f}, Thuế: {order['tax_vnd']:,.0f})."
                    )
                    st.rerun()
                except PaperTradingError as exc:
                    st.error(str(exc))

        st.space("small")
        with st.container(border=True):
            render_section_heading(
                tr("Tài khoản vốn ảo", "Virtual Cash Account", _lang),
                tr("Nạp vốn mô phỏng trong Paper Trading; không có thanh toán hay tiền thật.", "Top up simulated funds for paper trading; no real payments.", _lang),
            )
            with st.form("virtual_deposit_form"):
                deposit_vnd = st.number_input(
                    tr("Nạp thêm vốn ảo (VND)", "Virtual top-up amount (VND)", _lang),
                    min_value=100_000.0,
                    max_value=10_000_000_000.0,
                    value=10_000_000.0,
                    step=1_000_000.0,
                )
                deposit_note = st.text_input(tr("Ghi chú nạp vốn", "Deposit note", _lang), value=tr("Vốn luyện tập", "Practice capital", _lang))
                deposit_submit = st.form_submit_button(
                    tr("Nạp vốn ảo", "Add virtual cash", _lang),
                    icon=":material/add_card:",
                    width="stretch",
                )
            if deposit_submit:
                try:
                    db.deposit_virtual_cash(float(deposit_vnd), deposit_note)
                    st.success(tr(f"Đã cộng {deposit_vnd:,.0f} VND vốn ảo vào tài khoản.", f"Added {deposit_vnd:,.0f} VND virtual cash.", _lang))
                    st.rerun()
                except PaperTradingError as exc:
                    st.error(str(exc))

        with st.expander(tr("Cài đặt lại tài khoản Paper Trading", "Reset Paper Trading Account", _lang), icon=":material/restart_alt:"):
            reset_cap = st.number_input(
                tr("Vốn khởi tạo (VND)", "Initial capital (VND)", _lang),
                min_value=10_000_000.0,
                max_value=10_000_000_000.0,
                value=DEFAULT_INITIAL_CASH_VND,
                step=10_000_000.0,
                key="reset_cap_input",
            )
            if st.button(
                tr("Đặt lại tài khoản & xóa sổ lệnh", "Reset account & clear orders", _lang),
                icon=":material/delete:",
                type="secondary",
                width="stretch",
                key="reset_acct_btn",
            ):
                db.reset_account(float(reset_cap))
                st.success(tr("Đã đặt lại tài khoản Paper Trading.", "Paper trading account reset.", _lang))
                st.rerun()

    with right_desk:
        with st.container(border=True):
            render_section_heading(
                tr("Danh mục đang nắm giữ (Mark-to-Market)", "Current Holdings (Mark-to-Market)", _lang),
                tr("Định giá theo phiên Close gần nhất & tỷ trọng phân bổ.", "Valued at latest Close & portfolio allocation weights.", _lang),
            )
            if positions_df.empty:
                st.caption(tr("Danh mục hiện đang nắm giữ 100% tiền mặt. Hãy đặt lệnh BUY giả lập ở bên trái để bắt đầu.", "100% cash portfolio. Place a simulated BUY order on the left to start.", _lang))
            else:
                st.dataframe(
                    positions_df,
                    width="stretch",
                    hide_index=True,
                    alt="Bảng các vị thế cổ phiếu đang nắm giữ trong danh mục Paper Trading",
                )
                alloc_rows = [
                    {"Tài sản": str(r["Ticker"]), "Giá trị": float(r["Giá trị thị trường (VND)"])}
                    for _, r in positions_df.iterrows()
                ]
                if acct_summary["cash_vnd"] > 0:
                    alloc_rows.append({"Tài sản": "Tiền mặt (VND)", "Giá trị": float(acct_summary["cash_vnd"])})
                alloc_df = pd.DataFrame(alloc_rows)
                render_echarts_donut(
                    alloc_df["Tài sản"].tolist(),
                    alloc_df["Giá trị"].tolist(),
                    height=260,
                    alt="Biểu đồ tỷ trọng phân bổ tài sản giữa tiền mặt và các mã cổ phiếu đang nắm giữ",
                    key="paper_alloc_donut",
                )

        st.space("small")
        with st.container(border=True):
            render_section_heading(
                tr("Lịch sử sổ lệnh đã khớp", "Executed Order Ledger", _lang),
                tr("Tối đa 100 lệnh gần nhất lưu trong SQLite.", "Up to 100 latest orders persisted in SQLite.", _lang),
            )
            orders_df = db.get_orders(limit=100)
            if orders_df.empty:
                st.caption(tr("Chưa có lệnh giả lập nào được ghi nhận.", "No simulated orders recorded yet.", _lang))
            else:
                st.dataframe(
                    orders_df,
                    width="stretch",
                    hide_index=True,
                    alt=tr("Sổ lịch sử các lệnh mua bán giả lập đã khớp", "Simulated order execution history", _lang),
                )
                st.download_button(
                    tr("Tải sổ lệnh CSV", "Download order ledger CSV", _lang),
                    orders_df.to_csv(index=False).encode("utf-8-sig"),
                    "paper_orders_ledger.csv",
                    "text/csv",
                    icon=":material/download:",
                    key="download_orders_csv",
                )

# ==============================================================================
# TAB 4: SQLITE MODEL REGISTRY & SIGNAL JOURNAL
# ==============================================================================
if tab_registry.open:
  with tab_registry:
    with st.container(border=True):
        render_section_heading(
            tr("Lịch sử huấn luyện (Model Registry · SQLite)", "Training History (SQLite Model Registry)", _lang),
            tr("Tự động lưu phiên bản, tham số và điểm Validation/Test tại data/hose_analytics.db.", "Automatically tracks versions, parameters, and Validation/Test scores in data/hose_analytics.db.", _lang),
        )
        runs_df = db.list_model_runs(limit=50)
        if runs_df.empty:
            st.caption(tr("Chưa có lần chạy nào trong Model Registry. Hãy chạy huấn luyện ở tab đầu tiên.", "No runs recorded in Model Registry yet. Train a model in the first tab.", _lang))
        else:
            st.dataframe(
                runs_df,
                width="stretch",
                hide_index=True,
                alt=tr("Bảng lịch sử các lần huấn luyện mô hình trong SQLite Model Registry", "Model Registry runs history table", _lang),
            )
            st.download_button(
                tr("Tải lịch sử Model Registry CSV", "Download Model Registry CSV", _lang),
                runs_df.to_csv(index=False).encode("utf-8-sig"),
                "model_registry_runs.csv",
                "text/csv",
                icon=":material/download:",
                key="download_registry_csv",
            )

    st.space("small")
    with st.container(border=True):
        render_section_heading(
            tr("Nhật ký tín hiệu Paper Trading (SQLite & CSV)", "Paper Trading Signal Journal (SQLite & CSV)", _lang),
            tr("Tổng hợp tín hiệu dự báo đã lưu từ các phiên Backtest.", "Forecast signals archived from Backtest runs.", _lang),
        )
        db_signals = db.list_signals(limit=200)
        if not db_signals.empty:
            st.caption(tr(f"SQLite `paper_signals`: hiển thị {len(db_signals):,} bản ghi gần nhất.", f"SQLite `paper_signals`: showing latest {len(db_signals):,} records.", _lang))
            st.dataframe(
                db_signals,
                width="stretch",
                hide_index=True,
                alt=tr("Nhật ký tín hiệu giao dịch đã lưu trong cơ sở dữ liệu SQLite", "Archived SQLite paper trading signal journal", _lang),
            )
        else:
            saved_journal = load_paper_journal(JOURNAL_PATH)
            if not saved_journal.empty:
                st.caption(tr(f"CSV journal: hiển thị {min(len(saved_journal), 200):,}/{len(saved_journal):,} bản ghi.", f"CSV journal: showing {min(len(saved_journal), 200):,}/{len(saved_journal):,} records.", _lang))
                st.dataframe(
                    saved_journal.head(200),
                    width="stretch",
                    hide_index=True,
                    alt=tr("Nhật ký tín hiệu giao dịch đã lưu trong tệp CSV", "CSV paper trading signal journal", _lang),
                )
            else:
                st.caption(tr("Chưa có tín hiệu nào được lưu. Chạy Backtest ở tab 2 và bấm lưu.", "No saved signals yet. Run Backtest in tab 2 and save.", _lang))

# ==============================================================================
# TAB 5: USD STOCK PAPER TRADING SIMULATOR (DEMO QUOTES ONLY)
# ==============================================================================
if tab_usd.open:
  with tab_usd:
    usd_db = USDPaperTrading()
    summary = usd_db.summary()
    _prefs_u = st.session_state.get("user_prefs") or {}
    _cur_u = "VND" if str(_prefs_u.get("currency", "USD")).upper() == "VND" else "USD"
    _fx_u = get_active_fx_rate()

    render_kpi_grid([
        {
            "icon": "wallet",
            "label": tr(f"Tổng tài sản ảo ({_cur_u})", f"Total Virtual Equity ({_cur_u})", _lang),
            "value": format_display_money(summary["equity"], base_currency="USD", display_currency=_cur_u, fx=_fx_u),
            "delta": f"{summary['total_return']:+.2%}",
            "delta_tone": "pos" if summary["total_return"] >= 0 else "neg",
            "caption": f"1 USD={_fx_u.rate:,.0f} đ" if (_cur_u == "VND" and _fx_u.rate) else tr("tổng lợi suất", "total return", _lang),
            "variant": "mint",
        },
        {
            "icon": "database",
            "label": tr(f"Tiền mặt khả dụng ({_cur_u})", f"Available Cash ({_cur_u})", _lang),
            "value": format_display_money(summary["cash"], base_currency="USD", display_currency=_cur_u, fx=_fx_u),
            "caption": "USD Paper Account (Base USD)",
        },
        {
            "icon": "layers",
            "label": tr(f"Giá trị cổ phiếu ({_cur_u})", f"Holdings Value ({_cur_u})", _lang),
            "value": format_display_money(summary["market_value"], base_currency="USD", display_currency=_cur_u, fx=_fx_u),
            "caption": "Mark-to-Demo",
        },
        {
            "icon": "trending",
            "label": tr(f"Lãi/lỗ chưa thực hiện ({_cur_u})", f"Unrealized P&L ({_cur_u})", _lang),
            "value": format_display_money(summary["unrealized_pnl"], base_currency="USD", display_currency=_cur_u, fx=_fx_u, signed=True),
            "delta": f"{summary['total_return']:+.2%}",
            "delta_tone": "pos" if summary["unrealized_pnl"] >= 0 else "neg",
            "caption": "Unrealized P&L",
        },
    ])

    dep_col, tick_col = st.columns(2, gap="large")
    with dep_col:
        with st.container(border=True):
            render_section_heading(tr("Nạp vốn ảo (USD)", "Virtual Deposit (USD)", _lang), tr("Cộng thêm tiền mô phỏng vào tài khoản demo.", "Add simulated USD funds to your demo account.", _lang))
            with st.form("usd_virtual_deposit_form"):
                deposit_amount = st.number_input(
                    tr("Số tiền nạp ảo (USD)", "Virtual deposit (USD)", _lang),
                    min_value=1.0,
                    max_value=1_000_000.0,
                    value=10_000.0,
                    step=1_000.0,
                )
                deposit_note = st.text_input(tr("Ghi chú", "Note", _lang), value="Virtual demo deposit")
                submitted = st.form_submit_button(
                    tr("Nạp USD ảo", "Add virtual USD", _lang),
                    icon=":material/add_card:",
                    type="primary",
                    width="stretch",
                )
                if submitted:
                    try:
                        usd_db.deposit(deposit_amount)
                        st.success(tr(f"Đã cộng ${deposit_amount:,.2f} vào số dư mô phỏng.", f"Added ${deposit_amount:,.2f} to simulated balance.", _lang))
                        st.rerun()
                    except USDTradingError as exc:
                        st.error(str(exc))
    with tick_col:
        with st.container(border=True):
            render_section_heading(
                tr("Mô phỏng biến động giá demo", "Demo Price Tick Generator", _lang),
                tr("Sinh một bước giá ngẫu nhiên (±4%) để thử khớp lệnh. Không đại diện thị trường thật.", "Generate random demo tick (±4%) to test order matching. Not real market data.", _lang),
            )
            st.space("medium")
            if st.button(tr("Tạo bước giá demo mới", "Step demo prices", _lang), icon=":material/shuffle:", width="stretch"):
                rng = np.random.default_rng()
                for q in usd_db.quotes():
                    move = float(np.clip(rng.normal(0, 0.012), -0.04, 0.04))
                    usd_db.update_demo_quote(q["ticker"], max(0.01, q["price"] * (1 + move)))
                st.rerun()

    st.space("small")
    quotes = usd_db.quotes()
    quote_df = pd.DataFrame(quotes)
    if not quote_df.empty:
        with st.container(border=True):
            render_section_heading(tr("Bảng giá demo (USD)", "Demo Quote Board (USD)", _lang), tr("Cập nhật gần nhất trong cơ sở dữ liệu cục bộ.", "Latest demo quotes stored locally.", _lang))
            quote_df = quote_df.rename(
                columns={
                    "ticker": "Symbol",
                    "price": "Demo Price (USD)",
                    "updated_at": "Updated (UTC)",
                    "quote_type": "Quote Type",
                }
            )
            st.dataframe(
                quote_df[["Symbol", "Demo Price (USD)", "Updated (UTC)", "Quote Type"]],
                hide_index=True,
                width="stretch",
                alt=tr("Bảng giá cổ phiếu demo bằng USD", "Demo USD stock price table", _lang),
            )

    st.space("small")
    with st.container(border=True):
        render_section_heading(tr("Đặt lệnh mô phỏng USD", "Place Simulated USD Order", _lang), tr("Khớp ngay theo giá demo hiện tại; phí mô phỏng 0.10%.", "Executes immediately at current demo price; 0.10% simulated fee.", _lang))
        with st.form("usd_paper_order_form"):
            c1, c2, c3 = st.columns(3)
            symbols = [q["ticker"] for q in quotes]
            symbol = c1.selectbox(tr("Cổ phiếu", "Symbol", _lang), symbols)
            side_label = c2.selectbox(tr("Loại lệnh", "Side", _lang), ["MUA / BUY", "BÁN / SELL"])
            quantity = c3.number_input(tr("Số lượng cổ phiếu", "Shares", _lang), min_value=0.001, value=1.0, step=1.0)
            order_submit = st.form_submit_button(
                tr("Xác nhận lệnh ảo", "Submit virtual order", _lang),
                icon=":material/check_circle:",
                type="primary",
                width="stretch",
            )
            if order_submit:
                try:
                    res = usd_db.trade(symbol, "BUY" if side_label.startswith("MUA") else "SELL", quantity)
                    st.success(
                        f"{res['side']} {res['quantity']:g} {res['ticker']} @ "
                        f"${res['price']:,.2f}; fee ${res['fee']:,.2f}."
                    )
                    st.rerun()
                except USDTradingError as exc:
                    st.error(str(exc))

    st.space("small")
    port_col, hist_col = st.columns(2, gap="large")
    with port_col:
        with st.container(border=True):
            render_section_heading(tr("Danh mục đầu tư USD", "USD Portfolio", _lang), tr("Định giá theo giá demo gần nhất.", "Valued at latest demo prices.", _lang))
            positions = pd.DataFrame(usd_db.positions())
            if positions.empty:
                st.caption(tr("Bạn chưa sở hữu cổ phiếu nào. Hãy đặt lệnh BUY để bắt đầu.", "No open USD demo positions yet. Place a BUY order above.", _lang))
            else:
                st.dataframe(
                    positions,
                    hide_index=True,
                    width="stretch",
                    alt=tr("Bảng danh mục cổ phiếu USD đang nắm giữ", "Open USD demo holdings table", _lang),
                )
    with hist_col:
        with st.container(border=True):
            render_section_heading(tr("Lịch sử giao dịch USD", "USD Trade History", _lang), tr("100 lệnh gần nhất của tài khoản mô phỏng USD.", "Latest 100 demo USD orders.", _lang))
            orders = pd.DataFrame(usd_db.orders(limit=100))
            if orders.empty:
                st.caption(tr("Chưa có giao dịch.", "No trades yet.", _lang))
            else:
                st.dataframe(
                    orders,
                    hide_index=True,
                    width="stretch",
                    alt=tr("Lịch sử 100 lệnh giao dịch mô phỏng USD gần nhất", "Latest 100 simulated USD orders", _lang),
                )
                st.download_button(
                    tr("Tải lịch sử lệnh CSV", "Download USD trades CSV", _lang),
                    orders.to_csv(index=False).encode("utf-8-sig"),
                    "usd_paper_orders.csv",
                    "text/csv",
                    icon=":material/download:",
                    key="download_usd_orders",
                )
