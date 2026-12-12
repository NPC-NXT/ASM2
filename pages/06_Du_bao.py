from __future__ import annotations

import colorsys
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.decomposition import PCA
from sklearn.preprocessing import RobustScaler, StandardScaler
import streamlit as st

from src.dashboard_ui import (
    render_empty_panel,
    render_kpi_grid,
    render_page_header,
    render_section_heading,
    style_plotly_fig,
)
from src.data.cache import (
    build_market_board_snapshot_cached,
    load_processed_cached,
    run_clustering_cached,
)
from src.data.research import PROCESSED_PATH, PROJECT_ROOT, STAGING_PATH
from src.features.market_board import (
    CAFEF_PRICE_MULTIPLIER,
    classify_vn_price_color,
    compute_ticker_technicals,
    hose_price_bounds_vnd,
)
from src.models.clustering import FEATURE_SETS
from src.models.supervised import MODEL_DIR, predict_new_rows

ART = PROJECT_ROOT / "artifacts" / "clustering"
FP = ART / "features_conditional.csv"
LP = ART / "clustering_labels.csv"
PP = ART / "cluster_profiles.csv"
META_PATH = ART / "metadata.json"


def _artifacts_are_fresh() -> bool:
    if STAGING_PATH.exists():
        return False
    if not all(p.exists() for p in (FP, LP, PP, META_PATH)):
        return False
    try:
        meta = json.loads(META_PATH.read_text(encoding="utf-8"))
        saved_sha = meta.get("source_sha256")
        if not saved_sha or not PROCESSED_PATH.exists():
            return False
        current_sha = hashlib.sha256(PROCESSED_PATH.read_bytes()).hexdigest()
        return saved_sha == current_sha
    except Exception:
        return False


def _load_clustering_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    if _artifacts_are_fresh():
        return pd.read_csv(FP), pd.read_csv(LP), pd.read_csv(PP), {}
    return run_clustering_cached(random_state=42)


render_page_header(
    "RECORDS / STOCK LOOKUP & PROFILE",
    "Tra cứu mã & bảng giá HOSE",
    "Tra cứu thông tin giao dịch chuẩn sàn Việt Nam (Tham chiếu, Trần/Sàn ±7%, GTGD, RSI-14, Nến Nhật) và hồ sơ cụm doanh nghiệp.",
)
st.warning(
    "Dữ liệu CafeF có đơn vị giá gốc là nghìn đồng (đã nhân 1.000 để quy đổi VND tham khảo). "
    "Cluster ID là nhãn kỹ thuật từ Close chưa xác minh Corporate Actions, không phải khuyến nghị đầu tư.",
    icon=":material/info:",
)

try:
    raw = load_processed_cached()
    board_df = build_market_board_snapshot_cached()
except (FileNotFoundError, ValueError, OSError) as exc:
    render_empty_panel("Chưa có dữ liệu cổ phiếu", str(exc))
    st.stop()

raw["Date"] = pd.to_datetime(raw["Date"], errors="coerce")
raw["Ticker"] = raw["Ticker"].astype("string").str.strip().str.upper()
tickers = sorted(raw["Ticker"].dropna().astype(str).unique())

cluster_ready = all(p.exists() for p in (FP, LP, PP)) or len(tickers) >= 4
features = labels = profiles = None
live_diagnostics: dict = {}
if cluster_ready:
    try:
        features, labels, profiles, live_diagnostics = _load_clustering_data()
    except Exception:
        cluster_ready = False

tab_lookup, tab_board, tab_cluster = st.tabs(
    [
        "Hồ sơ cổ phiếu (Nến & Chỉ báo)",
        "Bảng giá tổng hợp (43 mã HOSE)",
        "Hồ sơ phân cụm & PCA 2D",
    ],
    on_change="rerun",
)

# ==============================================================================
# TAB 1: VIETSTOCK / FIREANT STYLE STOCK LOOKUP
# ==============================================================================
if tab_lookup.open:
    with tab_lookup:
        with st.container(border=True):
            c_sym, c_hor = st.columns([1.2, 1.8], vertical_alignment="bottom")
            selected_ticker = c_sym.selectbox(
                "Chọn mã cổ phiếu",
                tickers,
                index=tickers.index("FPT") if "FPT" in tickers else 0,
                key="lookup_ticker",
            )
            horizon_label = (
                c_hor.segmented_control(
                    "Khung đồ thị",
                    ["3 tháng", "6 tháng", "1 năm", "Toàn bộ"],
                    default="6 tháng",
                    selection_mode="single",
                    key="lookup_horizon",
                )
                or "6 tháng"
            )

        ticker_raw = raw[raw["Ticker"].eq(selected_ticker)].sort_values("Date").copy()
        tech_all = compute_ticker_technicals(ticker_raw, price_multiplier=CAFEF_PRICE_MULTIPLIER)
        if tech_all.empty:
            render_empty_panel("Không có dữ liệu hợp lệ", f"Mã {selected_ticker} chưa có đủ dữ liệu giá.")
            st.stop()

        days_map = {"3 tháng": 92, "6 tháng": 183, "1 năm": 365, "Toàn bộ": None}
        days = days_map[horizon_label]
        tech_view = (
            tech_all
            if days is None
            else tech_all[tech_all["Date"] >= tech_all["Date"].max() - pd.Timedelta(days=days)]
        )

        last_row = tech_all.iloc[-1]
        prev_row = tech_all.iloc[-2] if len(tech_all) > 1 else last_row
        close_vnd = float(last_row["Close"]) * CAFEF_PRICE_MULTIPLIER
        ref_vnd = float(prev_row["Close"]) * CAFEF_PRICE_MULTIPLIER
        floor_vnd, ceil_vnd = hose_price_bounds_vnd(ref_vnd)
        next_floor_vnd, next_ceil_vnd = hose_price_bounds_vnd(close_vnd)
        diff_vnd = close_vnd - ref_vnd
        chg_pct = (diff_vnd / ref_vnd * 100.0) if ref_vnd > 0 else 0.0
        status_label, status_color = classify_vn_price_color(close_vnd, ref_vnd, floor_vnd, ceil_vnd)

        rsi_val = float(last_row["RSI_14"]) if pd.notna(last_row["RSI_14"]) else np.nan
        ma20_vnd = float(last_row["MA20"]) * CAFEF_PRICE_MULTIPLIER if pd.notna(last_row["MA20"]) else np.nan
        rsi_state = (
            "Quá mua (>70)"
            if np.isfinite(rsi_val) and rsi_val >= 70
            else ("Quá bán (<30)" if np.isfinite(rsi_val) and rsi_val <= 30 else "Trung tính")
        )
        gtgd_ty = float(last_row["GTGD_Ty_VND"]) if pd.notna(last_row["GTGD_Ty_VND"]) else 0.0
        vol_ratio = (
            float(last_row["Volume"]) / float(last_row["Volume_MA20"])
            if pd.notna(last_row["Volume_MA20"]) and float(last_row["Volume_MA20"]) > 0
            else np.nan
        )

        render_kpi_grid([
            {
                "icon": "trending",
                "label": f"Giá đóng cửa · {selected_ticker}",
                "value": f"{close_vnd:,.0f} đ",
                "delta": f"{diff_vnd:+,.0f} đ ({chg_pct:+.2f}%)",
                "delta_tone": "pos" if diff_vnd > 0 else ("neg" if diff_vnd < 0 else "neu"),
                "caption": f"{status_label} · {last_row['Date']:%d/%m/%Y}",
                "variant": "mint",
            },
            {
                "icon": "layers",
                "label": "Biên độ HOSE phiên kế (±7%)",
                "value": f"{close_vnd:,.0f} TC",
                "delta": f"Trần {next_ceil_vnd:,.0f} · Sàn {next_floor_vnd:,.0f}",
                "delta_tone": "neu",
                "caption": f"Phiên vừa qua TC {ref_vnd:,.0f}",
            },
            {
                "icon": "database",
                "label": "Thanh khoản phiên cuối",
                "value": f"{gtgd_ty:,.1f} tỷ",
                "delta": f"{vol_ratio:.2f}x TB20" if np.isfinite(vol_ratio) else "—",
                "delta_tone": "pos" if np.isfinite(vol_ratio) and vol_ratio >= 1.2 else "neu",
                "caption": f"KL {int(last_row['Volume']):,} cp",
            },
            {
                "icon": "activity",
                "label": "Động lượng RSI(14)",
                "value": f"{rsi_val:.1f}" if np.isfinite(rsi_val) else "—",
                "delta": rsi_state,
                "delta_tone": "neg" if np.isfinite(rsi_val) and rsi_val >= 70 else ("pos" if np.isfinite(rsi_val) and rsi_val <= 30 else "neu"),
                "caption": f"MA20 {ma20_vnd:,.0f} đ" if np.isfinite(ma20_vnd) else "Chưa đủ 20 phiên",
            },
        ])

        # Vietnamese stock-board strip: 52W High/Low + AI signal (if saved model exists)
        tail_252 = tech_all.tail(252)
        high_52w = float(tail_252["High"].max()) * CAFEF_PRICE_MULTIPLIER
        low_52w = float(tail_252["Low"].min()) * CAFEF_PRICE_MULTIPLIER
        ai_note = "Chưa huấn luyện mô hình"
        clf_path = MODEL_DIR / "classification_best.joblib"
        if clf_path.exists():
            try:
                fc = predict_new_rows(raw.tail(15000), "classification", ticker=selected_ticker)
                if not fc.empty and "Probability_Up" in fc.columns:
                    p_up = float(fc.sort_values("Date").iloc[-1]["Probability_Up"])
                    ai_note = f"Xác suất tăng phiên sau: {p_up:.1%} ({'Tích cực' if p_up >= 0.55 else 'Thận trọng'})"
            except Exception:
                ai_note = "Chưa thể suy luận từ artifact hiện có"

        st.html(f"""
        <div style="display:flex;flex-wrap:wrap;gap:10px;align-items:center;background:#FFFFFF;border:1px solid #EAEAEF;border-radius:14px;padding:0.75rem 1rem;margin-bottom:1rem;font-size:0.82rem;">
          <span><b>Biên độ 52T:</b> <span style="color:#0891B2;font-weight:650;">{low_52w:,.0f} đ</span> – <span style="color:#9333EA;font-weight:650;">{high_52w:,.0f} đ</span></span>
          <span style="color:#D4D4DD;">|</span>
          <span><b>Trần/Sàn phiên cuối:</b> <span style="color:#9333EA;font-weight:650;">{ceil_vnd:,.0f}</span> / <span style="color:#CA8A04;font-weight:650;">{ref_vnd:,.0f}</span> / <span style="color:#0891B2;font-weight:650;">{floor_vnd:,.0f}</span></span>
          <span style="color:#D4D4DD;">|</span>
          <span><b>Tín hiệu AI:</b> {ai_note}</span>
        </div>
        """)

        with st.container(border=True):
            render_section_heading(
                f"Biểu đồ kỹ thuật {selected_ticker} (Nến Nhật · MA20/50 · Bollinger · Volume · RSI-14)",
                f"Khung {horizon_label.lower()} · Giá quy đổi VND (x1.000 từ Close CafeF).",
            )
            fig_ta = make_subplots(
                rows=3,
                cols=1,
                shared_xaxes=True,
                vertical_spacing=0.04,
                row_heights=[0.56, 0.22, 0.22],
            )
            fig_ta.add_trace(
                go.Candlestick(
                    x=tech_view["Date"],
                    open=tech_view["Open"] * CAFEF_PRICE_MULTIPLIER,
                    high=tech_view["High"] * CAFEF_PRICE_MULTIPLIER,
                    low=tech_view["Low"] * CAFEF_PRICE_MULTIPLIER,
                    close=tech_view["Close"] * CAFEF_PRICE_MULTIPLIER,
                    name=selected_ticker,
                    increasing_line_color="#0F7B4D",
                    decreasing_line_color="#DC2626",
                ),
                row=1,
                col=1,
            )
            fig_ta.add_trace(
                go.Scatter(
                    x=tech_view["Date"],
                    y=tech_view["MA20"] * CAFEF_PRICE_MULTIPLIER,
                    mode="lines",
                    name="MA20",
                    line=dict(color="#2563EB", width=1.6),
                ),
                row=1,
                col=1,
            )
            fig_ta.add_trace(
                go.Scatter(
                    x=tech_view["Date"],
                    y=tech_view["MA50"] * CAFEF_PRICE_MULTIPLIER,
                    mode="lines",
                    name="MA50",
                    line=dict(color="#D97706", width=1.6),
                ),
                row=1,
                col=1,
            )
            fig_ta.add_trace(
                go.Scatter(
                    x=tech_view["Date"],
                    y=tech_view["BB_Upper"] * CAFEF_PRICE_MULTIPLIER,
                    mode="lines",
                    name="BB Trên",
                    line=dict(color="#A1A1AA", width=1, dash="dot"),
                ),
                row=1,
                col=1,
            )
            fig_ta.add_trace(
                go.Scatter(
                    x=tech_view["Date"],
                    y=tech_view["BB_Lower"] * CAFEF_PRICE_MULTIPLIER,
                    mode="lines",
                    name="BB Dưới",
                    line=dict(color="#A1A1AA", width=1, dash="dot"),
                    fill="tonexty",
                    fillcolor="rgba(161, 161, 170, 0.08)",
                ),
                row=1,
                col=1,
            )

            bar_colors = np.where(
                tech_view["Close"] >= tech_view["Open"], "#10B981", "#EF4444"
            ).tolist()
            fig_ta.add_trace(
                go.Bar(
                    x=tech_view["Date"],
                    y=tech_view["Volume"],
                    name="KLGD",
                    marker_color=bar_colors,
                    showlegend=False,
                ),
                row=2,
                col=1,
            )
            fig_ta.add_trace(
                go.Scatter(
                    x=tech_view["Date"],
                    y=tech_view["RSI_14"],
                    mode="lines",
                    name="RSI(14)",
                    line=dict(color="#7C3AED", width=1.8),
                ),
                row=3,
                col=1,
            )
            fig_ta.add_hline(y=70, line_dash="dash", line_color="#DC2626", line_width=1, row=3, col=1)
            fig_ta.add_hline(y=30, line_dash="dash", line_color="#0F7B4D", line_width=1, row=3, col=1)

            style_plotly_fig(fig_ta, height=620, show_legend=True)
            fig_ta.update_layout(xaxis_rangeslider_visible=False, hovermode="x unified")
            fig_ta.update_yaxes(title_text="Giá (VND)", row=1, col=1)
            fig_ta.update_yaxes(title_text="KLGD", row=2, col=1)
            fig_ta.update_yaxes(title_text="RSI(14)", range=[0, 100], row=3, col=1)
            st.plotly_chart(
                fig_ta,
                width="stretch",
                alt=f"Biểu đồ nến Nhật, đường MA20, MA50, Bollinger Bands, khối lượng và RSI-14 của mã {selected_ticker}",
            )

        st.space("small")
        with st.container(border=True):
            render_section_heading(
                f"Lịch sử giao dịch 20 phiên gần nhất · {selected_ticker}",
                "Hiển thị giá VND tham khảo, biến động phiên, khối lượng và giá trị giao dịch ước tính.",
            )
            hist_20 = tech_view.tail(20).sort_values("Date", ascending=False).copy()
            hist_display = pd.DataFrame({
                "Ngày": hist_20["Date"].dt.strftime("%d/%m/%Y"),
                "Mở cửa": (hist_20["Open"] * CAFEF_PRICE_MULTIPLIER).round(0),
                "Cao nhất": (hist_20["High"] * CAFEF_PRICE_MULTIPLIER).round(0),
                "Thấp nhất": (hist_20["Low"] * CAFEF_PRICE_MULTIPLIER).round(0),
                "Đóng cửa": (hist_20["Close"] * CAFEF_PRICE_MULTIPLIER).round(0),
                "% Thay đổi": hist_20["Change_Pct"].round(2),
                "KLGD": hist_20["Volume"].round(0),
                "GTGD (Tỷ)": hist_20["GTGD_Ty_VND"].round(2),
                "RSI(14)": hist_20["RSI_14"].round(1),
            })
            st.dataframe(
                hist_display,
                hide_index=True,
                width="stretch",
                alt=f"Bảng lịch sử 20 phiên gần nhất của cổ phiếu {selected_ticker}",
                column_config={
                    "Mở cửa": st.column_config.NumberColumn(format="%,.0f"),
                    "Cao nhất": st.column_config.NumberColumn(format="%,.0f"),
                    "Thấp nhất": st.column_config.NumberColumn(format="%,.0f"),
                    "Đóng cửa": st.column_config.NumberColumn(format="%,.0f"),
                    "% Thay đổi": st.column_config.NumberColumn(format="%+.2f%%"),
                    "KLGD": st.column_config.NumberColumn(format="%,.0f"),
                    "GTGD (Tỷ)": st.column_config.NumberColumn(format="%,.2f"),
                    "RSI(14)": st.column_config.NumberColumn(format="%.1f"),
                },
            )

# ==============================================================================
# TAB 2: VIETNAMESE STOCK BOARD SNAPSHOT (SSI iBoard / VNDirect STYLE)
# ==============================================================================
if tab_board.open:
    with tab_board:
        if board_df.empty:
            render_empty_panel("Chưa tạo được bảng giá", "Dữ liệu không đủ các cột OHLCV.")
        else:
            board_view = board_df.copy()
            if cluster_ready and labels is not None and not labels.empty:
                # Attach default KMeans k=3 StandardScaler cluster if available
                default_labs = labels[
                    labels["Algorithm"].eq("KMeans")
                    & labels["Scaler"].eq("StandardScaler")
                    & labels["Parameters"].astype(str).str.contains('"n_clusters": 3', regex=False)
                ][["Ticker", "Cluster"]].drop_duplicates("Ticker")
                if not default_labs.empty:
                    default_labs = default_labs.rename(columns={"Ticker": "Mã CP"})
                    default_labs["Cụm KMeans(3)"] = default_labs["Cluster"].map(lambda x: f"Cụm {int(x)}")
                    board_view = board_view.merge(default_labs[["Mã CP", "Cụm KMeans(3)"]], on="Mã CP", how="left")

            n_up = int(board_view["Trạng thái"].isin(["Tăng", "Trần"]).sum())
            n_flat = int(board_view["Trạng thái"].eq("Tham chiếu").sum())
            n_down = int(board_view["Trạng thái"].isin(["Giảm", "Sàn"]).sum())
            total_gtgd = float(board_view["GTGD (Tỷ)"].sum())

            render_kpi_grid([
                {"icon": "trending", "label": "Số mã Tăng / Trần", "value": str(n_up), "delta_tone": "pos", "caption": "Sắc xanh / tím", "variant": "mint"},
                {"icon": "layers", "label": "Đứng giá (Tham chiếu)", "value": str(n_flat), "caption": "Sắc vàng"},
                {"icon": "activity", "label": "Số mã Giảm / Sàn", "value": str(n_down), "delta_tone": "neg", "caption": "Sắc đỏ / xanh lơ"},
                {"icon": "wallet", "label": "Tổng GTGD ước tính", "value": f"{total_gtgd:,.1f} tỷ", "caption": "Phiên dữ liệu cuối"},
            ])

            with st.container(border=True):
                f_left, f_right = st.columns([2, 1], vertical_alignment="bottom")
                status_filter = (
                    f_left.segmented_control(
                        "Lọc nhanh bảng giá",
                        ["Tất cả", "Tăng / Trần", "Giảm / Sàn", "RSI > 70 (Quá mua)", "RSI < 30 (Quá bán)"],
                        default="Tất cả",
                        selection_mode="single",
                        key="board_status_filter",
                    )
                    or "Tất cả"
                )
                search_code = f_right.text_input(
                    "Tìm theo mã",
                    placeholder="VD: FPT, HPG...",
                    key="board_ticker_search",
                ).strip().upper()

                filtered = board_view.copy()
                if status_filter == "Tăng / Trần":
                    filtered = filtered[filtered["Trạng thái"].isin(["Tăng", "Trần"])]
                elif status_filter == "Giảm / Sàn":
                    filtered = filtered[filtered["Trạng thái"].isin(["Giảm", "Sàn"])]
                elif status_filter.startswith("RSI > 70"):
                    filtered = filtered[filtered["RSI(14)"].fillna(-1) >= 70]
                elif status_filter.startswith("RSI < 30"):
                    filtered = filtered[filtered["RSI(14)"].fillna(999) <= 30]
                if search_code:
                    filtered = filtered[filtered["Mã CP"].str.contains(search_code, na=False)]

                st.caption(f"Hiển thị {len(filtered)}/{len(board_view)} mã cổ phiếu ở phiên gần nhất.")
                st.dataframe(
                    filtered,
                    hide_index=True,
                    width="stretch",
                    alt="Bảng giá điện tử tổng hợp 43 cổ phiếu HOSE với giá tham chiếu, trần, sàn, khối lượng và RSI-14",
                    column_config={
                        "Mã CP": st.column_config.TextColumn(pinned=True),
                        "Tham chiếu": st.column_config.NumberColumn(format="%,.0f"),
                        "Trần (+7%)": st.column_config.NumberColumn(format="%,.0f"),
                        "Sàn (-7%)": st.column_config.NumberColumn(format="%,.0f"),
                        "Mở cửa": st.column_config.NumberColumn(format="%,.0f"),
                        "Cao nhất": st.column_config.NumberColumn(format="%,.0f"),
                        "Thấp nhất": st.column_config.NumberColumn(format="%,.0f"),
                        "Đóng cửa": st.column_config.NumberColumn(format="%,.0f"),
                        "+/- (VND)": st.column_config.NumberColumn(format="%+,.0f"),
                        "% Thay đổi": st.column_config.NumberColumn(format="%+.2f%%"),
                        "KLGD": st.column_config.NumberColumn(format="%,.0f"),
                        "GTGD (Tỷ)": st.column_config.NumberColumn(format="%,.2f"),
                        "KL / TB20": st.column_config.NumberColumn(format="%.2fx"),
                        "RSI(14)": st.column_config.NumberColumn(format="%.1f"),
                        "MA20 (VND)": st.column_config.NumberColumn(format="%,.0f"),
                        "Đỉnh 52T": st.column_config.NumberColumn(format="%,.0f"),
                        "Đáy 52T": st.column_config.NumberColumn(format="%,.0f"),
                    },
                )
                st.download_button(
                    "Tải bảng giá CSV",
                    filtered.to_csv(index=False).encode("utf-8-sig"),
                    "hose_market_board.csv",
                    "text/csv",
                    icon=":material/download:",
                )

# ==============================================================================
# TAB 3: CLUSTERING PROFILES & PCA 2D MAP
# ==============================================================================
if tab_cluster.open:
    with tab_cluster:
        if not cluster_ready or features is None or labels is None or profiles is None:
            render_empty_panel(
                "Chưa có kết quả phân cụm",
                "Hãy nạp dữ liệu Processed và chạy thí nghiệm tại trang Phân cụm.",
            )
        else:
            if live_diagnostics.get("insufficient_history_tickers"):
                st.warning(
                    "Các mã chưa đủ 21 phiên nên tạm chưa xuất hiện trên bản đồ cụm: "
                    + ", ".join(live_diagnostics["insufficient_history_tickers"])
                )

            configs = (
                labels[["Feature_Set", "Algorithm", "Scaler", "Parameters"]]
                .drop_duplicates()
                .reset_index(drop=True)
            )
            configs["label"] = configs.apply(
                lambda r: f"{r.Algorithm} · {r.Feature_Set} · {r.Scaler} · {r.Parameters}", axis=1
            )

            with st.container(border=True):
                choice = st.selectbox("Cấu hình phân cụm", configs["label"].tolist(), key="profile_cluster_cfg")
            cfg = configs.loc[configs["label"].eq(choice)].iloc[0]

            mask = (
                labels["Feature_Set"].eq(cfg.Feature_Set)
                & labels["Algorithm"].eq(cfg.Algorithm)
                & labels["Scaler"].eq(cfg.Scaler)
                & labels["Parameters"].eq(cfg.Parameters)
            )
            labs = labels.loc[mask, ["Ticker", "Cluster"]].copy()
            prof = profiles.loc[
                profiles["Feature_Set"].eq(cfg.Feature_Set)
                & profiles["Algorithm"].eq(cfg.Algorithm)
                & profiles["Scaler"].eq(cfg.Scaler)
                & profiles["Parameters"].eq(cfg.Parameters)
            ].copy()

            n_clusters = int(labs.loc[labs["Cluster"].ne(-1), "Cluster"].nunique())
            n_noise = int(labs["Cluster"].eq(-1).sum())

            render_kpi_grid([
                {
                    "icon": "layers",
                    "label": "Doanh nghiệp phân loại",
                    "value": str(len(labs)),
                    "caption": f"Thuật toán {cfg.Algorithm}",
                },
                {
                    "icon": "sparkles",
                    "label": "Số cụm (không tính noise)",
                    "value": str(n_clusters),
                    "delta": str(cfg.Scaler),
                    "delta_tone": "pos",
                    "caption": str(cfg.Feature_Set),
                    "variant": "mint",
                },
                {
                    "icon": "activity",
                    "label": "Noise DBSCAN",
                    "value": str(n_noise),
                    "caption": "Mã tách biệt ngoài cụm chính",
                },
            ])

            left, right = st.columns([1, 1.25], gap="large")
            with left:
                with st.container(border=True):
                    render_section_heading("Quy mô từng cụm", "Số lượng doanh nghiệp thuộc mỗi nhãn kỹ thuật.")
                    counts = (
                        labs.assign(Cụm=labs["Cluster"].map(lambda x: "Noise (-1)" if x == -1 else f"Cụm {x}"))
                        .groupby("Cụm")
                        .size()
                        .reset_index(name="Số mã")
                    )
                    fig = px.bar(
                        counts,
                        x="Cụm",
                        y="Số mã",
                        color="Cụm",
                        color_discrete_sequence=["#F15A29", "#18181B", "#10B981", "#6366F1", "#F59E0B"],
                    )
                    fig.update_traces(marker_cornerradius=6)
                    style_plotly_fig(fig, height=320, show_legend=False)
                    st.plotly_chart(
                        fig,
                        width="stretch",
                        alt="Biểu đồ cột số lượng doanh nghiệp trong từng cụm kỹ thuật",
                    )

            with right:
                with st.container(border=True):
                    render_section_heading("Hồ sơ đặc trưng theo cụm", "Giá trị tổng hợp trung vị trên từng cụm.")
                    st.dataframe(
                        prof.drop(columns=["Tickers"], errors="ignore"),
                        hide_index=True,
                        width="stretch",
                        alt="Bảng hồ sơ đặc trưng trung vị của từng cụm doanh nghiệp",
                    )

            st.space("small")

            with st.container(border=True):
                pca_hdr_left, pca_hdr_right = st.columns([2.2, 1], vertical_alignment="center")
                with pca_hdr_left:
                    render_section_heading(
                        "Bản đồ phân cụm PCA 2D",
                        "PCA giảm chiều để trực quan hóa; vòng tròn nét đứt là phạm vi quan sát của cụm.",
                    )
                with pca_hdr_right:
                    show_pca_labels = st.toggle(
                        "Hiển thị nhãn mã trên bản đồ",
                        value=True,
                        key="pca_show_labels",
                    )

                feature_cols = FEATURE_SETS[cfg.Feature_Set]
                scaler = StandardScaler() if cfg.Scaler == "StandardScaler" else RobustScaler()
                X = scaler.fit_transform(features[feature_cols])
                coords = PCA(n_components=2, random_state=42).fit_transform(X)
                plot = labs.merge(features[["Ticker"]], on="Ticker", how="left").reset_index(drop=True)
                plot["PC1"] = coords[:, 0]
                plot["PC2"] = coords[:, 1]
                plot["Cụm"] = plot["Cluster"].map(lambda x: "Noise (-1)" if x == -1 else f"Cụm {x}")

                def _ticker_color(ticker_name: str, used: set[str]) -> str:
                    base = int(hashlib.sha256(ticker_name.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
                    for step in range(360):
                        hue = (base + step * 0.618033988749895) % 1.0
                        r, g, b = colorsys.hsv_to_rgb(hue, 0.72, 0.78)
                        color = f"#{int(r * 255):02x}{int(g * 255):02x}{int(b * 255):02x}"
                        if color not in used:
                            used.add(color)
                            return color
                    raise RuntimeError("Không tạo được màu riêng cho mã cổ phiếu.")

                used_colors: set[str] = set()
                plot["Point_Color"] = [_ticker_color(t, used_colors) for t in plot["Ticker"].astype(str)]

                fig_pca = go.Figure()
                cluster_palette = {
                    -1: "#71717A",
                    0: "#10B981",
                    1: "#141414",
                    2: "#2563EB",
                    3: "#D97706",
                    4: "#7C3AED",
                    5: "#0891B2",
                }
                for cluster, group in plot.groupby("Cluster"):
                    if int(cluster) != -1 and len(group) >= 2:
                        cx, cy = group["PC1"].mean(), group["PC2"].mean()
                        radius = max(float(np.sqrt((group["PC1"] - cx) ** 2 + (group["PC2"] - cy) ** 2).max()) * 1.12, 0.08)
                        theta = np.linspace(0, 2 * np.pi, 120)
                        fig_pca.add_trace(
                            go.Scatter(
                                x=cx + radius * np.cos(theta),
                                y=cy + radius * np.sin(theta),
                                mode="lines",
                                line=dict(color=cluster_palette.get(int(cluster), "#71717A"), width=1.8, dash="dash"),
                                fill="toself",
                                fillcolor=cluster_palette.get(int(cluster), "#71717A"),
                                opacity=0.09,
                                name=f"Vùng bao cụm {cluster}",
                                hoverinfo="skip",
                            )
                        )

                positions = ["top center", "bottom center", "top right", "bottom left"]
                for idx, r in plot.iterrows():
                    fig_pca.add_trace(
                        go.Scatter(
                            x=[r.PC1],
                            y=[r.PC2],
                            mode="markers+text" if show_pca_labels else "markers",
                            text=[r.Ticker] if show_pca_labels else None,
                            textposition=positions[idx % len(positions)],
                            textfont=dict(size=10, color="#141414"),
                            name=r.Ticker,
                            legendgroup=r.Ticker,
                            marker=dict(size=11, color=r.Point_Color, line=dict(color="white", width=1.4)),
                            customdata=[[int(r.Cluster), r.Ticker]],
                            hovertemplate="Mã: <b>%{customdata[1]}</b><br>Cụm: %{customdata[0]}<extra></extra>",
                        )
                    )

                for cluster, group in plot.groupby("Cluster"):
                    fig_pca.add_trace(
                        go.Scatter(
                            x=[group["PC1"].mean()],
                            y=[group["PC2"].mean()],
                            mode="markers",
                            marker=dict(
                                symbol="x",
                                size=14,
                                color=cluster_palette.get(int(cluster), "#71717A"),
                                line=dict(width=2),
                            ),
                            name=f"Tâm cụm {cluster}",
                        )
                    )

                style_plotly_fig(fig_pca, height=620, show_legend=True)
                fig_pca.update_layout(
                    xaxis_title="Thành phần chính PC1",
                    yaxis_title="Thành phần chính PC2",
                    legend=dict(orientation="v", yanchor="top", y=1, xanchor="left", x=1.02),
                )
                fig_pca.update_yaxes(scaleanchor="x", scaleratio=1)
                st.plotly_chart(
                    fig_pca,
                    width="stretch",
                    alt="Bản đồ phân cụm doanh nghiệp trong không gian PCA 2D",
                )

            st.space("small")

            with st.container(border=True):
                render_section_heading("Tra cứu chi tiết doanh nghiệp", "Xem nhãn kỹ thuật, đặc trưng chi tiết và các mã cùng cụm.")
                ticker_cls = st.selectbox("Chọn mã cổ phiếu", sorted(features["Ticker"].astype(str).unique()), key="profile_ticker")
                row = features.loc[features["Ticker"].astype(str).eq(ticker_cls)].iloc[0]
                lab = labs.loc[labs["Ticker"].astype(str).eq(ticker_cls), "Cluster"]
                c1, c2 = st.columns([1, 2.2], gap="large")
                with c1:
                    cluster_label = f"Cụm {int(lab.iloc[0])}" if len(lab) and int(lab.iloc[0]) != -1 else ("Noise (-1)" if len(lab) else "Chưa có")
                    st.metric("Nhãn cụm kỹ thuật", cluster_label)
                    members = (
                        labs.loc[labs["Cluster"].eq(int(lab.iloc[0])), "Ticker"].astype(str).tolist()
                        if len(lab)
                        else []
                    )
                    if members:
                        chips = "".join(f'<span class="ticker">{m}</span>' for m in members)
                        st.caption("Doanh nghiệp cùng cụm:")
                        st.html(f'<div style="margin-top:4px;">{chips}</div>')
                    st.space("small")
                    st.download_button(
                        "Tải hồ sơ doanh nghiệp CSV",
                        features.to_csv(index=False).encode("utf-8-sig"),
                        "company_features.csv",
                        "text/csv",
                        icon=":material/download:",
                        width="stretch",
                    )
                with c2:
                    st.dataframe(
                        pd.DataFrame({
                            "Đặc trưng": row.index.astype(str),
                            "Giá trị": [
                                f"{val:,.6g}" if isinstance(val, (int, float, np.number)) else str(val)
                                for val in row.values
                            ],
                        }),
                        hide_index=True,
                        width="stretch",
                        alt=f"Bảng chi tiết các chỉ số đặc trưng của doanh nghiệp {ticker_cls}",
                    )
