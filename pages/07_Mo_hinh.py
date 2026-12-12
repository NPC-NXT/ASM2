from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import confusion_matrix, roc_curve
import streamlit as st

from src.dashboard_ui import (
    render_kpi_grid,
    render_page_header,
    render_section_heading,
    style_plotly_fig,
)
from src.data.cache import build_market_board_snapshot_cached, clear_data_caches, load_processed_cached
from src.data.database import AnalyticsDB, DEFAULT_INITIAL_CASH_VND, HOSE_LOT_SIZE, PaperTradingError
from src.data.research import PROJECT_ROOT, merge_staging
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
from src.models.supervised import (
    MODEL_DIR,
    compute_calibration_curve,
    make_supervised_frame,
    predict_new_rows,
    run_experiments,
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

render_page_header(
    "EXECUTION / FORECASTING & PAPER TRADING",
    "Trung tâm mô hình, dự báo & giao dịch giả lập",
    "Huấn luyện hồi quy/phân loại chống rò rỉ thời gian, hiệu chỉnh xác suất Platt, "
    "mô phỏng quy tắc sàn HOSE (Open t+1, Lô 100 cp, T+2, ±7%, Thuế 0.1%) và quản lý danh mục SQLite.",
)
st.warning(
    "Dữ liệu lịch sử đóng gói hiện được xác định là CafeF (đơn vị giá nghìn đồng). "
    "Mọi mô phỏng Backtest và Paper Trading chỉ phục vụ nghiên cứu, không kết nối broker và không gửi lệnh thật.",
    icon=":material/info:",
)

try:
    raw = load_processed_cached()
except Exception as exc:
    st.error(f"Không đọc được dữ liệu: {exc}")
    st.stop()

raw["Date"] = pd.to_datetime(raw["Date"], errors="coerce")
raw = raw.sort_values(["Ticker", "Date"])

db = AnalyticsDB()
latest_close_rows = raw.dropna(subset=["Date", "Close"]).groupby("Ticker", as_index=False).last()
latest_prices_vnd = {
    str(r.Ticker): float(r.Close) * CAFEF_PRICE_MULTIPLIER
    for r in latest_close_rows.itertuples(index=False)
}
latest_market_date = raw["Date"].max().strftime("%Y-%m-%d")

render_kpi_grid([
    {
        "icon": "layers",
        "label": "Mã cổ phiếu khả dụng",
        "value": str(raw["Ticker"].nunique()),
        "caption": "Sẵn sàng huấn luyện & khớp lệnh",
    },
    {
        "icon": "database",
        "label": "Tổng bản ghi huấn luyện",
        "value": f"{len(raw):,}",
        "caption": "Processed + Staging",
    },
    {
        "icon": "calendar",
        "label": "Ngày dữ liệu gần nhất",
        "value": raw["Date"].max().strftime("%d/%m/%Y"),
        "delta": "Sẵn sàng",
        "delta_tone": "pos",
        "caption": "Đồng bộ SQLite",
        "variant": "mint",
    },
])

with st.expander("Bổ sung dữ liệu mới (CSV/XLSX vào staging dùng chung)", expanded=False, icon=":material/upload_file:"):
    st.caption(
        "File gốc được lưu nguyên bản tại data/raw/, kiểm định schema/OHLC chuẩn trước khi hợp nhất vào data/staging/."
    )
    upload = st.file_uploader("Thêm lịch sử giao dịch", type=["csv", "xlsx"], key="phase2_upload")
    if upload is not None:
        try:
            content = upload.getvalue()
            uploaded_df = read_stock_file(upload.name, content)
            mapping = suggest_column_mapping(uploaded_df.columns)
            validation = validate_stock_frame(uploaded_df, mapping)
            if not validation.is_valid:
                st.error(
                    "File chưa đạt kiểm tra bắt buộc (hãy dùng trang Dữ liệu để ánh xạ thủ công nếu tên cột khác chuẩn):"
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
                    f"Đã lưu bản gốc và hợp nhất {len(validation.data):,} dòng hợp lệ "
                    f"(tổng staging: {total_staged:,} dòng)."
                )
        except (StockFileError, ValueError, OSError) as exc:
            st.error(f"Không thể nạp file: {exc}")

tab_train, tab_backtest, tab_desk, tab_registry, tab_usd = st.tabs(
    [
        "Huấn luyện & Dự báo",
        "Backtest chiến lược",
        "Giao dịch giả lập",
        "Lịch sử mô hình",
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
            "Cấu hình huấn luyện mô hình",
            "Chia Train / Validation nội bộ / Test theo Target_Next_Date để chống rò rỉ dữ liệu thời gian.",
        )
        task_options = [
            "Hồi quy · Dự báo giá đóng cửa phiên kế tiếp",
            "Phân loại · Dự báo tăng/giảm phiên kế tiếp",
        ]
        task_label = st.segmented_control(
            "Bài toán dự báo",
            task_options,
            default=task_options[0],
            selection_mode="single",
            key="phase2_task_radio",
        ) or task_options[0]
        task = "regression" if task_label.startswith("Hồi quy") else "classification"

        opt1, opt2 = st.columns(2)
        tune = opt1.checkbox(
            "Tối ưu siêu tham số Random Forest (GridSearchCV theo thời gian)",
            value=False,
            key="phase2_tune_checkbox",
        )
        calibrate = False
        if task == "classification":
            calibrate = opt2.checkbox(
                "Hiệu chỉnh xác suất Platt (fit trên tập Validation nội bộ)",
                value=True,
                key="phase2_calibrate_checkbox",
                help="Hiệu chỉnh xác suất dự báo tăng bằng Platt Scaling để sát với tần suất thực tế hơn (giảm Brier score).",
            )

        if st.button(
            "Huấn luyện và đánh giá",
            icon=":material/model_training:",
            type="primary",
            width="stretch",
            key="phase2_train_btn",
        ):
            try:
                with st.spinner("Đang tạo 19 đặc trưng, chia Train/Val/Test theo thời gian và huấn luyện..."):
                    result = run_experiments(raw, task, tune=tune, calibrate=calibrate)
                st.session_state[f"phase2_{task}"] = result
                if task == "classification":
                    st.session_state.pop("phase2_backtest", None)
                sel_metric = result["metadata"].get("selection_metric", "Validation")
                run_id = result["metadata"].get("registry_run_id")
                run_tag = f" · Đã lưu Model Registry Run #{run_id}" if run_id else ""
                st.success(
                    f"Hoàn tất {task}. Mô hình được chọn theo {sel_metric}: **{result['best_name']}**{run_tag}."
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
                    "Kết quả từ artifacts đã lưu",
                    "Hiển thị lần huấn luyện gần nhất trên đĩa (chưa chạy lại trong phiên hiện tại).",
                )
                st.dataframe(
                    saved_metrics,
                    width="stretch",
                    hide_index=True,
                    alt="Bảng chỉ số đánh giá các mô hình đã lưu từ lần huấn luyện trước",
                )
            pred_path = MODEL_DIR / f"{task}_predictions.csv"
            imp_path = MODEL_DIR / f"{task}_feature_importance.csv"
            if pred_path.exists():
                saved_pred = pd.read_csv(pred_path)
                st.space("small")
                with st.container(border=True):
                    render_section_heading("Kiểm thử ngoài mẫu đã lưu", "Đối chiếu dự báo và thực tế trên tập Test.")
                    model_names = sorted(saved_pred["Model"].dropna().unique())
                    saved_model = st.selectbox(
                        "Mô hình trong artifacts", model_names, key=f"saved_model_{task}"
                    )
                    saved_view = saved_pred[saved_pred["Model"].eq(saved_model)].copy()
                    if task == "regression" and {"Target_Next_Close", "Prediction"}.issubset(saved_view.columns):
                        saved_tickers = sorted(saved_view["Ticker"].dropna().astype(str).unique())
                        saved_ticker = st.selectbox(
                            "Chọn mã xem Actual vs Predicted", saved_tickers, key="saved_reg_ticker"
                        )
                        tv = saved_view[saved_view["Ticker"].astype(str).eq(saved_ticker)].sort_values(
                            "Target_Next_Date"
                        )
                        fig_saved = go.Figure()
                        fig_saved.add_trace(
                            go.Scatter(
                                x=tv["Target_Next_Date"],
                                y=tv["Target_Next_Close"],
                                mode="lines",
                                name="Thực tế (Close)",
                                line=dict(color="#18181B", width=2.2),
                            )
                        )
                        fig_saved.add_trace(
                            go.Scatter(
                                x=tv["Target_Next_Date"],
                                y=tv["Prediction"],
                                mode="lines",
                                name=f"Dự báo ({saved_model})",
                                line=dict(color="#F15A29", width=2.2, dash="dash"),
                            )
                        )
                        style_plotly_fig(
                            fig_saved,
                            height=360,
                            show_legend=True,
                            title=f"Actual vs Predicted Close · {saved_ticker}",
                        )
                        fig_saved.update_layout(hovermode="x unified")
                        st.plotly_chart(
                            fig_saved,
                            width="stretch",
                            alt=f"So sánh giá đóng cửa thực tế và dự báo của mã {saved_ticker}",
                        )
                    elif task == "classification" and {"Target_Direction", "Prediction"}.issubset(
                        saved_view.columns
                    ):
                        cm = confusion_matrix(
                            saved_view["Target_Direction"].astype(int),
                            saved_view["Prediction"].astype(int),
                            labels=[0, 1],
                        )
                        cm_fig = px.imshow(
                            cm,
                            text_auto=True,
                            x=["Dự báo giảm/đi ngang", "Dự báo tăng"],
                            y=["Thực tế giảm/đi ngang", "Thực tế tăng"],
                            color_continuous_scale=["#FFF4F0", "#FF8A65", "#F15A29", "#18181B"],
                        )
                        style_plotly_fig(cm_fig, height=340, title=f"Confusion Matrix · {saved_model}")
                        st.plotly_chart(
                            cm_fig,
                            width="stretch",
                            alt=f"Ma trận nhầm lẫn của mô hình {saved_model}",
                        )
            if imp_path.exists():
                st.space("small")
                with st.container(border=True):
                    render_section_heading("Độ quan trọng của đặc trưng (Feature Importance)")
                    saved_imp = pd.read_csv(imp_path).head(18).sort_values("Importance")
                    imp_fig = px.bar(
                        saved_imp,
                        x="Importance",
                        y="Feature",
                        orientation="h",
                        color_discrete_sequence=["#F15A29"],
                    )
                    imp_fig.update_traces(marker_cornerradius=5)
                    style_plotly_fig(imp_fig, height=400)
                    st.plotly_chart(
                        imp_fig,
                        width="stretch",
                        alt="Biểu đồ thanh ngang mức độ quan trọng của các đặc trưng đầu vào",
                    )
        except Exception as exc:
            st.warning(f"Không thể đọc artifacts cũ: {exc}")

    if result:
        metrics = result["metrics"].copy()
        meta = result["metadata"]
        test_start_label = meta.get("test_start_target_date") or meta.get("test_start", "N/A")
        sel_metric = meta.get("selection_metric", "Validation")
        cal_text = " · Platt Calibration: Bật" if meta.get("calibrated") else ""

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
                    fig = px.bar(
                        metrics,
                        x="Model",
                        y="Test_RMSE",
                        color="Model",
                        color_discrete_sequence=["#F15A29", "#18181B", "#10B981", "#6366F1"],
                    )
                    fig.update_traces(marker_cornerradius=6)
                    style_plotly_fig(fig, height=340, title="RMSE trên tập Test (càng thấp càng tốt)")
                    st.plotly_chart(
                        fig,
                        width="stretch",
                        alt="So sánh chỉ số Test RMSE giữa các mô hình hồi quy",
                    )
                with c_right:
                    gap_cols = [c for c in ["Train_RMSE", "Val_RMSE", "Test_RMSE"] if c in metrics.columns]
                    gap = metrics[["Model", *gap_cols]].melt("Model", var_name="Tập", value_name="RMSE").dropna()
                    fig_gap = px.bar(
                        gap,
                        x="Model",
                        y="RMSE",
                        color="Tập",
                        barmode="group",
                        color_discrete_sequence=["#F15A29", "#18181B", "#10B981"],
                    )
                    fig_gap.update_traces(marker_cornerradius=5)
                    style_plotly_fig(
                        fig_gap,
                        height=340,
                        show_legend=True,
                        title="Chênh lệch Train / Validation / Test RMSE",
                    )
                    st.plotly_chart(
                        fig_gap,
                        width="stretch",
                        alt="So sánh RMSE giữa ba tập Train, Validation và Test để kiểm tra overfitting",
                    )
            else:
                fig = px.bar(
                    metrics,
                    x="Model",
                    y="Test_F1",
                    color="Model",
                    color_discrete_sequence=["#F15A29", "#18181B", "#10B981", "#6366F1"],
                )
                fig.update_traces(marker_cornerradius=6)
                style_plotly_fig(fig, height=340, title="F1-score trên tập Test")
                st.plotly_chart(
                    fig,
                    width="stretch",
                    alt="So sánh F1-score trên tập Test giữa các mô hình phân loại",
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
                    cm_fig = px.imshow(
                        cm,
                        text_auto=True,
                        x=["Dự báo giảm/đi ngang", "Dự báo tăng"],
                        y=["Thực tế giảm/đi ngang", "Thực tế tăng"],
                        color_continuous_scale=["#FFF4F0", "#FF8A65", "#F15A29", "#18181B"],
                    )
                    style_plotly_fig(cm_fig, height=340, title=f"Confusion Matrix · {selected_eval}")
                    st.plotly_chart(
                        cm_fig,
                        width="stretch",
                        alt=f"Ma trận nhầm lẫn của mô hình {selected_eval}",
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
                        roc_fig = go.Figure()
                        roc_fig.add_trace(
                            go.Scatter(x=fpr, y=tpr, mode="lines", name="ROC", line=dict(color="#10B981", width=2.4))
                        )
                        roc_fig.add_trace(
                            go.Scatter(
                                x=[0, 1], y=[0, 1], mode="lines", name="Ngẫu nhiên",
                                line={"dash": "dash", "color": "#A1A1AA"},
                            )
                        )
                        style_plotly_fig(roc_fig, height=340, show_legend=True, title=f"ROC Curve · {selected_eval}")
                        roc_fig.update_layout(xaxis_title="False Positive Rate", yaxis_title="True Positive Rate")
                        st.plotly_chart(
                            roc_fig,
                            width="stretch",
                            alt=f"Đường cong ROC của mô hình {selected_eval}",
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
                        cal_fig = go.Figure()
                        cal_fig.add_trace(
                            go.Scatter(
                                x=cal_df["Bin_Pred_Mean"],
                                y=cal_df["Bin_True_Rate"],
                                mode="lines+markers",
                                name=selected_eval,
                                line=dict(color="#141414", width=2.2),
                                marker=dict(size=8, color="#10B981"),
                            )
                        )
                        cal_fig.add_trace(
                            go.Scatter(
                                x=[0, 1], y=[0, 1], mode="lines",
                                name="Hiệu chỉnh hoàn hảo",
                                line=dict(dash="dash", color="#A1A1AA"),
                            )
                        )
                        style_plotly_fig(
                            cal_fig,
                            height=340,
                            show_legend=True,
                            title=f"Reliability Diagram · {selected_eval}",
                        )
                        cal_fig.update_layout(
                            xaxis_title="Xác suất dự báo trung bình",
                            yaxis_title="Tần suất tăng thực tế",
                        )
                        st.plotly_chart(
                            cal_fig,
                            width="stretch",
                            alt=f"Biểu đồ hiệu chỉnh xác suất Reliability Diagram của {selected_eval}",
                        )

            if result["importance"] is not None:
                imp = result["importance"].head(18).sort_values("Importance")
                imp_fig = px.bar(
                    imp,
                    x="Importance",
                    y="Feature",
                    orientation="h",
                    color_discrete_sequence=["#F15A29"],
                )
                imp_fig.update_traces(marker_cornerradius=5)
                style_plotly_fig(imp_fig, height=380, title="Feature Importance · Random Forest")
                st.plotly_chart(
                    imp_fig,
                    width="stretch",
                    alt="Biểu đồ thanh ngang mức độ quan trọng của các đặc trưng từ Random Forest",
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

    st.space("small")
    with st.container(border=True):
        render_section_heading(
            "Dự báo phiên kế tiếp",
            "Suy luận từ mô hình tốt nhất đã lưu cho một mã cổ phiếu cụ thể.",
        )
        model_path = MODEL_DIR / f"{task}_best.joblib"
        if model_path.exists():
            tickers = sorted(raw["Ticker"].dropna().astype(str).unique())
            f1, f2 = st.columns([1.4, 1], vertical_alignment="bottom")
            ticker = f1.selectbox("Mã cổ phiếu", tickers, key=f"forecast_ticker_{task}")
            if f2.button(
                "Dự báo phiên tiếp theo",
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
                        st.warning("Chưa đủ lịch sử để tạo đặc trưng (cần ít nhất 20 phiên hợp lệ).")
                    else:
                        latest = forecast.sort_values("Date").iloc[-1]
                        if task == "regression":
                            st.metric(
                                f"Giá đóng cửa dự báo phiên sau · {ticker}",
                                f"{latest['Prediction']:,.2f}",
                                delta=f"{latest['Predicted_Return']:+.2%}",
                            )
                        else:
                            if "Probability_Up" in latest and pd.notna(latest["Probability_Up"]):
                                prob_up = float(latest["Probability_Up"])
                                st.metric(
                                    f"Xác suất tăng phiên sau · {ticker}",
                                    f"{prob_up:.1%}",
                                    delta="Tăng" if prob_up >= 0.5 else "Giảm/đi ngang",
                                )
                            else:
                                direction = "Tăng" if int(latest["Prediction"]) == 1 else "Giảm/đi ngang"
                                st.metric(f"Hướng dự báo phiên sau · {ticker}", direction)
                        st.caption(
                            f"Dựa trên dữ liệu đến {latest['Date']:%d/%m/%Y}. Đây là dự báo mô hình, không phải khuyến nghị đầu tư."
                        )
                except Exception as exc:
                    st.error(f"Không thể dự báo: {exc}")
        else:
            st.caption("Huấn luyện mô hình ở phần trên trước khi sử dụng chức năng dự báo phiên kế tiếp.")

        if model_path.exists():
            st.divider()
            render_section_heading(
                "Bộ lọc tín hiệu toàn rổ 43 mã (Signal Screener)",
                "Chạy suy luận phiên kế tiếp cho toàn bộ mã để tìm cơ hội nổi bật kèm biên độ Trần/Sàn HOSE.",
            )
            if st.button(
                "Quét tín hiệu toàn bộ 43 mã",
                icon=":material/radar:",
                key=f"screener_btn_{task}",
            ):
                try:
                    latest_dates = sorted(raw["Date"].dropna().unique())[-60:]
                    recent_panel = raw[raw["Date"].isin(latest_dates)]
                    all_fc = predict_new_rows(recent_panel, task)
                    if all_fc.empty:
                        st.warning("Chưa đủ lịch sử (20 phiên) để quét tín hiệu.")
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
                except Exception as exc:
                    st.error(f"Không thể quét tín hiệu toàn rổ: {exc}")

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
                "Hãy chuyển sang tab **Huấn luyện & Dự báo**, chọn bài toán **Phân loại** và bấm "
                "**Huấn luyện và đánh giá** để chạy Backtest trên tập Test.",
                icon=":material/info:",
            )
        else:
            bt_options = [
                "Chuẩn sàn HOSE (Open t+1 · Lô 100 cp · T+2 · ±7% · Thuế 0.1%)",
                "Nhanh (Close-to-Close · Tỷ trọng liên tục)",
            ]
            bt_mode = st.segmented_control(
                "Chế độ mô phỏng khớp lệnh",
                bt_options,
                default=bt_options[0],
                selection_mode="single",
                key="bt_engine_mode",
            ) or bt_options[0]
            is_hose_mode = bt_mode.startswith("Chuẩn sàn HOSE")

            c1, c2, c3, c4 = st.columns(4)
            threshold = c1.slider("Ngưỡng xác suất tăng", 0.50, 0.90, 0.55, 0.01, key="bt_threshold")
            fee = c2.number_input("Phí giao dịch (bps/chiều)", 0.0, 100.0, 15.0, 1.0, key="bt_fee")
            slip = c3.number_input("Trượt giá (bps)", 0.0, 100.0, 10.0, 1.0, key="bt_slip")
            sell_tax = c4.number_input("Thuế bán HOSE (bps)", 0.0, 100.0, 10.0, 1.0, key="bt_tax")

            c5, c6, c7 = st.columns([1, 1, 1.6])
            max_pos = c5.slider("Tỷ trọng tối đa / mã", 0.05, 0.50, 0.15, 0.05, key="bt_max_pos")
            settlement_days = c6.number_input(
                "Khóa thanh toán T+N (phiên)", 0, 5, 2, 1, key="bt_settlement", disabled=not is_hose_mode
            )
            bt_models = [
                m for m in sorted(clf_result["predictions"]["Model"].unique()) if not m.startswith("Naive")
            ]
            selected_bt = c7.selectbox("Mô hình dùng cho backtest", bt_models, key="paper_model")

            if st.button(
                "Chạy Backtest trên tập Test",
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
                "label": "Lợi nhuận chiến lược",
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
                "caption": "Equal-Weight danh mục",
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
                "label": "Vốn cuối (từ 100tr)",
                "value": f"{bt_metrics['final_capital_vnd'] / 1e6:,.2f} tr",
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
            eq_fig = go.Figure()
            eq_fig.add_trace(
                go.Scatter(
                    x=daily["Date"],
                    y=daily["Equity"],
                    mode="lines",
                    name=f"Chiến lược ({bt_state['model']})",
                    line=dict(color="#F15A29", width=2.5),
                    fill="tozeroy",
                    fillcolor="rgba(241, 90, 41, 0.12)",
                )
            )
            eq_fig.add_trace(
                go.Scatter(
                    x=daily["Date"],
                    y=daily["Benchmark_Equity"],
                    mode="lines",
                    name="Benchmark Equal-Weight (Buy & Hold)",
                    line=dict(color="#A1A1AA", width=1.8, dash="dash"),
                )
            )
            style_plotly_fig(eq_fig, height=340, show_legend=True)
            eq_fig.update_layout(xaxis_title="", yaxis_title="Hệ số vốn (bắt đầu = 1.0)", hovermode="x unified")
            st.plotly_chart(
                eq_fig,
                width="stretch",
                alt="So sánh đường cong vốn chiến lược sau chi phí với Benchmark Buy and Hold",
            )

            if "Drawdown" in daily.columns and not daily.empty:
                dd_fig = go.Figure()
                dd_fig.add_trace(
                    go.Scatter(
                        x=daily["Date"],
                        y=daily["Drawdown"] * 100.0,
                        mode="lines",
                        name="Drawdown (%)",
                        line=dict(color="#DC2626", width=1.8),
                        fill="tozeroy",
                        fillcolor="rgba(220, 38, 38, 0.12)",
                    )
                )
                style_plotly_fig(dd_fig, height=200, show_legend=False)
                dd_fig.update_layout(yaxis_title="Drawdown (%)", hovermode="x unified")
                st.plotly_chart(
                    dd_fig,
                    width="stretch",
                    alt="Biểu đồ mức sụt giảm từ đỉnh Drawdown của chiến lược trong giai đoạn backtest",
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

    render_kpi_grid([
        {
            "icon": "wallet",
            "label": "Tổng tài sản ròng (NAV)",
            "value": f"{acct_summary['nav_vnd'] / 1e6:,.2f} tr",
            "delta": f"{acct_summary['total_return_pct']:+.2%}",
            "delta_tone": "pos" if acct_summary["total_return_pct"] >= 0 else "neg",
            "caption": "VND · Mark-to-Market",
            "variant": "mint",
        },
        {
            "icon": "database",
            "label": "Tiền mặt khả dụng",
            "value": f"{acct_summary['cash_vnd'] / 1e6:,.2f} tr",
            "caption": "Sẵn sàng đặt lệnh mua",
        },
        {
            "icon": "layers",
            "label": "Giá trị cổ phiếu",
            "value": f"{acct_summary['equity_value_vnd'] / 1e6:,.2f} tr",
            "caption": f"{len(positions_df)} mã đang nắm giữ",
        },
        {
            "icon": "trending",
            "label": "Tổng Lãi / Lỗ",
            "value": f"{acct_summary['total_pnl_vnd'] / 1e6:+,.2f} tr",
            "delta": f"Đã chốt {acct_summary['realized_pnl_vnd'] / 1e6:+,.2f} tr",
            "delta_tone": "pos" if acct_summary["total_pnl_vnd"] >= 0 else "neg",
            "caption": "VND",
        },
    ])

    left_desk, right_desk = st.columns([1.05, 1.5], gap="large")
    with left_desk:
        with st.container(border=True):
            render_section_heading(
                "Đặt lệnh giả lập HOSE (Lô 100 cp)",
                "Kiểm tra biên độ Trần/Sàn ±7%, bước giá HOSE; phí 15 bps, thuế bán 10 bps.",
            )
            all_tickers = sorted(latest_prices_vnd.keys())
            order_ticker = st.selectbox("Chọn mã giao dịch", all_tickers, key="paper_order_ticker")
            ref_price_vnd = round_to_hose_tick(latest_prices_vnd.get(order_ticker, 20_000.0))
            floor_vnd, ceil_vnd = hose_price_bounds_vnd(ref_price_vnd)
            tick_vnd = hose_tick_size_vnd(ref_price_vnd)

            held_qty = 0
            if not positions_df.empty and order_ticker in set(positions_df["Ticker"]):
                held_qty = int(positions_df.loc[positions_df["Ticker"].eq(order_ticker), "Khối lượng"].iloc[0])

            max_buy_lots = int(acct_summary["cash_vnd"] // (ref_price_vnd * HOSE_LOT_SIZE * 1.0015)) if ref_price_vnd > 0 else 0
            max_buy_qty = max_buy_lots * HOSE_LOT_SIZE

            st.html(f"""
            <div style="display:flex;flex-wrap:wrap;gap:10px;align-items:center;background:#F7F7F5;border:1px solid #EAEAEF;border-radius:10px;padding:0.55rem 0.75rem;margin-bottom:0.65rem;font-size:0.78rem;">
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
                    "Khối lượng (bội số 100 cp)",
                    min_value=HOSE_LOT_SIZE,
                    max_value=1_000_000,
                    step=HOSE_LOT_SIZE,
                    key=qty_key,
                )
                o_price = st.number_input(
                    "Giá đặt giả định (VND)",
                    min_value=float(tick_vnd),
                    value=float(ref_price_vnd),
                    step=float(tick_vnd),
                    key=f"paper_price_{order_ticker}",
                )
                enforce_band = st.checkbox(
                    f"Áp dụng biên độ HOSE ±7% ({floor_vnd:,.0f} – {ceil_vnd:,.0f} VND)",
                    value=True,
                    key="paper_enforce_band",
                )
                o_note = st.text_input("Ghi chú chiến lược", value="Tín hiệu mô hình nghiên cứu")
                submitted = st.form_submit_button(
                    "Khớp lệnh giả lập",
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
                "Tài khoản vốn ảo",
                "Nạp vốn mô phỏng trong Paper Trading; không có thanh toán hay tiền thật.",
            )
            with st.form("virtual_deposit_form"):
                deposit_vnd = st.number_input(
                    "Nạp thêm vốn ảo (VND)",
                    min_value=100_000.0,
                    max_value=10_000_000_000.0,
                    value=10_000_000.0,
                    step=1_000_000.0,
                )
                deposit_note = st.text_input("Ghi chú nạp vốn", value="Vốn luyện tập")
                deposit_submit = st.form_submit_button(
                    "Nạp vốn ảo",
                    icon=":material/add_card:",
                    width="stretch",
                )
            if deposit_submit:
                try:
                    db.deposit_virtual_cash(float(deposit_vnd), deposit_note)
                    st.success(f"Đã cộng {deposit_vnd:,.0f} VND vốn ảo vào tài khoản.")
                    st.rerun()
                except PaperTradingError as exc:
                    st.error(str(exc))

        with st.expander("Cài đặt lại tài khoản Paper Trading", icon=":material/restart_alt:"):
            reset_cap = st.number_input(
                "Vốn khởi tạo (VND)",
                min_value=10_000_000.0,
                max_value=10_000_000_000.0,
                value=DEFAULT_INITIAL_CASH_VND,
                step=10_000_000.0,
                key="reset_cap_input",
            )
            if st.button(
                "Đặt lại tài khoản & xóa sổ lệnh",
                icon=":material/delete:",
                type="secondary",
                width="stretch",
                key="reset_acct_btn",
            ):
                db.reset_account(float(reset_cap))
                st.success("Đã đặt lại tài khoản Paper Trading.")
                st.rerun()

    with right_desk:
        with st.container(border=True):
            render_section_heading("Danh mục đang nắm giữ (Mark-to-Market)", "Định giá theo phiên Close gần nhất & tỷ trọng phân bổ.")
            if positions_df.empty:
                st.caption("Danh mục hiện đang nắm giữ 100% tiền mặt. Hãy đặt lệnh BUY giả lập ở bên trái để bắt đầu.")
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
                pie_fig = px.pie(
                    alloc_df,
                    values="Giá trị",
                    names="Tài sản",
                    hole=0.62,
                    color_discrete_sequence=["#F15A29", "#18181B", "#10B981", "#6366F1", "#F59E0B", "#EC4899"],
                )
                style_plotly_fig(pie_fig, height=250, show_legend=True)
                pie_fig.update_traces(textinfo="percent", textposition="inside")
                st.plotly_chart(
                    pie_fig,
                    width="stretch",
                    alt="Biểu đồ tỷ trọng phân bổ tài sản giữa tiền mặt và các mã cổ phiếu đang nắm giữ",
                )

        st.space("small")
        with st.container(border=True):
            render_section_heading("Lịch sử sổ lệnh đã khớp", "Tối đa 100 lệnh gần nhất lưu trong SQLite.")
            orders_df = db.get_orders(limit=100)
            if orders_df.empty:
                st.caption("Chưa có lệnh giả lập nào được ghi nhận.")
            else:
                st.dataframe(
                    orders_df,
                    width="stretch",
                    hide_index=True,
                    alt="Sổ lịch sử các lệnh mua bán giả lập đã khớp",
                )
                st.download_button(
                    "Tải sổ lệnh CSV",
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
            "Lịch sử huấn luyện (Model Registry · SQLite)",
            "Tự động lưu phiên bản, tham số và điểm Validation/Test tại data/hose_analytics.db.",
        )
        runs_df = db.list_model_runs(limit=50)
        if runs_df.empty:
            st.caption("Chưa có lần chạy nào trong Model Registry. Hãy chạy huấn luyện ở tab đầu tiên.")
        else:
            st.dataframe(
                runs_df,
                width="stretch",
                hide_index=True,
                alt="Bảng lịch sử các lần huấn luyện mô hình trong SQLite Model Registry",
            )
            st.download_button(
                "Tải lịch sử Model Registry CSV",
                runs_df.to_csv(index=False).encode("utf-8-sig"),
                "model_registry_runs.csv",
                "text/csv",
                icon=":material/download:",
                key="download_registry_csv",
            )

    st.space("small")
    with st.container(border=True):
        render_section_heading(
            "Nhật ký tín hiệu Paper Trading (SQLite & CSV)",
            "Tổng hợp tín hiệu dự báo đã lưu từ các phiên Backtest.",
        )
        db_signals = db.list_signals(limit=200)
        if not db_signals.empty:
            st.caption(f"SQLite `paper_signals`: hiển thị {len(db_signals):,} bản ghi gần nhất.")
            st.dataframe(
                db_signals,
                width="stretch",
                hide_index=True,
                alt="Nhật ký tín hiệu giao dịch đã lưu trong cơ sở dữ liệu SQLite",
            )
        else:
            saved_journal = load_paper_journal(JOURNAL_PATH)
            if not saved_journal.empty:
                st.caption(f"CSV journal: hiển thị {min(len(saved_journal), 200):,}/{len(saved_journal):,} bản ghi.")
                st.dataframe(
                    saved_journal.head(200),
                    width="stretch",
                    hide_index=True,
                    alt="Nhật ký tín hiệu giao dịch đã lưu trong tệp CSV",
                )
            else:
                st.caption("Chưa có tín hiệu nào được lưu. Chạy Backtest ở tab 2 và bấm lưu.")

# ==============================================================================
# TAB 5: USD STOCK PAPER TRADING SIMULATOR (DEMO QUOTES ONLY)
# ==============================================================================
if tab_usd.open:
  with tab_usd:
    st.warning(
        "CHỈ LÀ MÔ PHỎNG: không nhận tiền thật, không kết nối ngân hàng/broker. "
        "Các giá khởi tạo là dữ liệu demo minh họa; không dùng để ra quyết định đầu tư.",
        icon=":material/science:",
    )
    usd_db = USDPaperTrading()
    summary = usd_db.summary()

    render_kpi_grid([
        {
            "icon": "wallet",
            "label": "Tổng tài sản ảo (USD)",
            "value": f"${summary['equity']:,.2f}",
            "delta": f"{summary['total_return']:+.2%}",
            "delta_tone": "pos" if summary["total_return"] >= 0 else "neg",
            "caption": "tổng lợi suất",
            "variant": "mint",
        },
        {
            "icon": "database",
            "label": "Tiền mặt khả dụng",
            "value": f"${summary['cash']:,.2f}",
            "caption": "USD Paper Account",
        },
        {
            "icon": "layers",
            "label": "Giá trị cổ phiếu",
            "value": f"${summary['market_value']:,.2f}",
            "caption": "Mark-to-Demo",
        },
        {
            "icon": "trending",
            "label": "Lãi/lỗ chưa thực hiện",
            "value": f"${summary['unrealized_pnl']:+,.2f}",
            "delta": f"{summary['total_return']:+.2%}",
            "delta_tone": "pos" if summary["unrealized_pnl"] >= 0 else "neg",
            "caption": "Unrealized P&L",
        },
    ])

    dep_col, tick_col = st.columns(2, gap="large")
    with dep_col:
        with st.container(border=True):
            render_section_heading("Nạp vốn ảo (USD)", "Cộng thêm tiền mô phỏng vào tài khoản demo.")
            with st.form("usd_virtual_deposit_form"):
                deposit_amount = st.number_input(
                    "Số tiền nạp ảo (USD)",
                    min_value=1.0,
                    max_value=1_000_000.0,
                    value=10_000.0,
                    step=1_000.0,
                )
                deposit_note = st.text_input("Ghi chú", value="Virtual demo deposit")
                submitted = st.form_submit_button(
                    "Nạp USD ảo",
                    icon=":material/add_card:",
                    type="primary",
                    width="stretch",
                )
                if submitted:
                    try:
                        usd_db.deposit(deposit_amount)
                        st.success(f"Đã cộng ${deposit_amount:,.2f} vào số dư mô phỏng.")
                        st.rerun()
                    except USDTradingError as exc:
                        st.error(str(exc))
    with tick_col:
        with st.container(border=True):
            render_section_heading(
                "Mô phỏng biến động giá demo",
                "Sinh một bước giá ngẫu nhiên (±4%) để thử khớp lệnh. Không đại diện thị trường thật.",
            )
            st.space("medium")
            if st.button("Tạo bước giá demo mới", icon=":material/shuffle:", width="stretch"):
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
            render_section_heading("Bảng giá demo (USD)", "Cập nhật gần nhất trong cơ sở dữ liệu cục bộ.")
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
                alt="Bảng giá cổ phiếu demo bằng USD",
            )

    st.space("small")
    with st.container(border=True):
        render_section_heading("Đặt lệnh mô phỏng USD", "Khớp ngay theo giá demo hiện tại; phí mô phỏng 0.10%.")
        with st.form("usd_paper_order_form"):
            c1, c2, c3 = st.columns(3)
            symbols = [q["ticker"] for q in quotes]
            symbol = c1.selectbox("Cổ phiếu", symbols)
            side_label = c2.selectbox("Loại lệnh", ["MUA / BUY", "BÁN / SELL"])
            quantity = c3.number_input("Số lượng cổ phiếu", min_value=0.001, value=1.0, step=1.0)
            order_submit = st.form_submit_button(
                "Xác nhận lệnh ảo",
                icon=":material/check_circle:",
                type="primary",
                width="stretch",
            )
            if order_submit:
                try:
                    res = usd_db.trade(symbol, "BUY" if side_label.startswith("MUA") else "SELL", quantity)
                    st.success(
                        f"{res['side']} {res['quantity']:g} {res['ticker']} @ "
                        f"${res['price']:,.2f}; phí ${res['fee']:,.2f}."
                    )
                    st.rerun()
                except USDTradingError as exc:
                    st.error(str(exc))

    st.space("small")
    port_col, hist_col = st.columns(2, gap="large")
    with port_col:
        with st.container(border=True):
            render_section_heading("Danh mục đầu tư USD", "Định giá theo giá demo gần nhất.")
            positions = pd.DataFrame(usd_db.positions())
            if positions.empty:
                st.caption("Bạn chưa sở hữu cổ phiếu nào. Hãy đặt lệnh BUY để bắt đầu.")
            else:
                st.dataframe(
                    positions,
                    hide_index=True,
                    width="stretch",
                    alt="Bảng danh mục cổ phiếu USD đang nắm giữ",
                )
    with hist_col:
        with st.container(border=True):
            render_section_heading("Lịch sử giao dịch USD", "100 lệnh gần nhất của tài khoản mô phỏng USD.")
            orders = pd.DataFrame(usd_db.orders(limit=100))
            if orders.empty:
                st.caption("Chưa có giao dịch.")
            else:
                st.dataframe(
                    orders,
                    hide_index=True,
                    width="stretch",
                    alt="Lịch sử 100 lệnh giao dịch mô phỏng USD gần nhất",
                )
                st.download_button(
                    "Tải lịch sử lệnh CSV",
                    orders.to_csv(index=False).encode("utf-8-sig"),
                    "usd_paper_orders.csv",
                    "text/csv",
                    icon=":material/download:",
                    key="download_usd_orders",
                )
