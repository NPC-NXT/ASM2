from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from src.dashboard_ui import (
    render_empty_panel,
    render_kpi_grid,
    render_page_header,
    render_section_heading,
    style_plotly_fig,
)
from src.data.cache import (
    build_conditional_features_cached,
    load_processed_cached,
)
from src.features.market_board import (
    CAFEF_PRICE_MULTIPLIER,
    compute_cross_ticker_comparison,
    compute_period_risk_summary,
    compute_ticker_technicals,
)

render_page_header(
    "INTELLIGENCE / EXPLORATORY ANALYTICS",
    "Phân tích kỹ thuật & định lượng",
    "Phân tích biểu đồ nến Nhật, đường trung bình MA, Bollinger, MACD, Drawdown và so sánh tương quan đa cổ phiếu HOSE.",
)

try:
    df = load_processed_cached()
except (FileNotFoundError, ValueError, OSError) as exc:
    render_empty_panel("Chưa có dữ liệu để phân tích", str(exc))
    st.stop()

df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
df["Ticker"] = df["Ticker"].astype("string").str.strip().str.upper()
tickers = sorted(df["Ticker"].dropna().astype(str).unique())

# Sync topbar global_horizon cleanly when changed
default_period_map = {
    "6 tháng": "6 tháng gần nhất",
    "1 năm": "1 năm gần nhất",
    "Toàn bộ": "Toàn bộ dữ liệu",
}
global_h = st.session_state.get("global_horizon", "1 năm")
if "eda_period" not in st.session_state or st.session_state.get("_eda_last_global_h") != global_h:
    st.session_state["eda_period"] = default_period_map.get(global_h, "1 năm gần nhất")
    st.session_state["_eda_last_global_h"] = global_h

with st.container(border=True):
    c1, c2 = st.columns([1.15, 1.85], vertical_alignment="bottom")
    ticker = c1.selectbox(
        "Chọn mã cổ phiếu",
        tickers,
        index=tickers.index("FPT") if "FPT" in tickers else 0,
        key="eda_ticker",
    )
    period = (
        c2.segmented_control(
            "Khoảng hiển thị",
            ["6 tháng gần nhất", "1 năm gần nhất", "Toàn bộ dữ liệu"],
            selection_mode="single",
            key="eda_period",
        )
        or "1 năm gần nhất"
    )

view_raw = df[df["Ticker"].eq(ticker)].sort_values("Date").copy()
tech_all = compute_ticker_technicals(view_raw, price_multiplier=CAFEF_PRICE_MULTIPLIER)
days = {"6 tháng gần nhất": 183, "1 năm gần nhất": 365, "Toàn bộ dữ liệu": None}[period]
if days is not None and not tech_all.empty:
    tech = tech_all[tech_all["Date"] >= tech_all["Date"].max() - pd.Timedelta(days=days)].copy()
else:
    tech = tech_all.copy()

risk = compute_period_risk_summary(tech)
last_close_vnd = float(tech["Close"].iloc[-1]) * CAFEF_PRICE_MULTIPLIER if not tech.empty else 0.0
last_chg_pct = float(tech["Change_Pct"].iloc[-1]) if not tech.empty and pd.notna(tech["Change_Pct"].iloc[-1]) else 0.0

render_kpi_grid([
    {
        "icon": "layers",
        "label": f"Giá đóng cửa gần nhất ({ticker})",
        "value": f"{last_close_vnd:,.0f} đ",
        "delta": f"{last_chg_pct:+.2f}% phiên cuối",
        "delta_tone": "pos" if last_chg_pct > 0 else ("neg" if last_chg_pct < 0 else "neu"),
        "caption": f"{len(tech):,} phiên",
    },
    {
        "icon": "trending",
        "label": "Hiệu suất tích lũy trong kỳ",
        "value": f"{risk['total_return_pct']:+.2f}%",
        "delta": f"CAGR {risk['cagr_pct']:+.1f}%/năm" if pd.notna(risk["cagr_pct"]) else "—",
        "delta_tone": "pos" if risk["total_return_pct"] >= 0 else "neg",
        "caption": period.lower(),
        "variant": "mint",
    },
    {
        "icon": "activity",
        "label": "Rủi ro (Biến động & MDD)",
        "value": f"{risk['ann_vol_pct']:.1f}%/năm" if pd.notna(risk["ann_vol_pct"]) else "—",
        "delta": f"MDD {risk['max_drawdown_pct']:.2f}%",
        "delta_tone": "neg" if risk["max_drawdown_pct"] < -10 else "neu",
        "caption": f"Sharpe {risk['sharpe']:.2f}" if pd.notna(risk["sharpe"]) else "Rf = 0%",
    },
    {
        "icon": "database",
        "label": "GTGD trung bình / phiên",
        "value": f"{risk['avg_gtgd_ty']:,.1f} tỷ",
        "delta": f"VaR 95%: {risk['var_95_pct']:.2f}%" if pd.notna(risk["var_95_pct"]) else None,
        "delta_tone": "neu",
        "caption": "Quy đổi từ Close CafeF",
    },
])

tab_ta, tab_risk, tab_compare, tab_features = st.tabs(
    [
        "Biểu đồ kỹ thuật (Nến · MA · MACD)",
        "Lợi suất, Rủi ro & Drawdown",
        "So sánh đa mã & Tương quan",
        "Đặc trưng rủi ro phân cụm",
    ],
    on_change="rerun",
)

# ==============================================================================
# TAB 1: CANDLESTICK + BOLLINGER + MA + MACD + VOLUME
# ==============================================================================
if tab_ta.open:
    with tab_ta:
        with st.container(border=True):
            h_left, h_right = st.columns([2, 1.3], vertical_alignment="center")
            with h_left:
                render_section_heading(
                    f"{ticker} · Biểu đồ nến Nhật & Chỉ báo xu hướng",
                    "Giá quy đổi VND (x1.000 từ Close CafeF); chưa điều chỉnh Corporate Actions.",
                )
            with h_right:
                overlays = st.pills(
                    "Lớp chỉ báo",
                    ["MA20", "MA50", "Bollinger (20,2)"],
                    default=["MA20", "MA50", "Bollinger (20,2)"],
                    selection_mode="multi",
                    key="eda_overlays",
                )

            fig = make_subplots(
                rows=3,
                cols=1,
                shared_xaxes=True,
                vertical_spacing=0.04,
                row_heights=[0.56, 0.22, 0.22],
            )
            fig.add_trace(
                go.Candlestick(
                    x=tech["Date"],
                    open=tech["Open"] * CAFEF_PRICE_MULTIPLIER,
                    high=tech["High"] * CAFEF_PRICE_MULTIPLIER,
                    low=tech["Low"] * CAFEF_PRICE_MULTIPLIER,
                    close=tech["Close"] * CAFEF_PRICE_MULTIPLIER,
                    name=ticker,
                    increasing_line_color="#0F7B4D",
                    decreasing_line_color="#DC2626",
                ),
                row=1,
                col=1,
            )
            if "MA20" in overlays:
                fig.add_trace(
                    go.Scatter(
                        x=tech["Date"],
                        y=tech["MA20"] * CAFEF_PRICE_MULTIPLIER,
                        mode="lines",
                        name="MA20",
                        line=dict(color="#2563EB", width=1.6),
                    ),
                    row=1,
                    col=1,
                )
            if "MA50" in overlays:
                fig.add_trace(
                    go.Scatter(
                        x=tech["Date"],
                        y=tech["MA50"] * CAFEF_PRICE_MULTIPLIER,
                        mode="lines",
                        name="MA50",
                        line=dict(color="#D97706", width=1.6),
                    ),
                    row=1,
                    col=1,
                )
            if "Bollinger (20,2)" in overlays:
                fig.add_trace(
                    go.Scatter(
                        x=tech["Date"],
                        y=tech["BB_Upper"] * CAFEF_PRICE_MULTIPLIER,
                        mode="lines",
                        name="BB Trên",
                        line=dict(color="#A1A1AA", width=1, dash="dot"),
                    ),
                    row=1,
                    col=1,
                )
                fig.add_trace(
                    go.Scatter(
                        x=tech["Date"],
                        y=tech["BB_Lower"] * CAFEF_PRICE_MULTIPLIER,
                        mode="lines",
                        name="BB Dưới",
                        line=dict(color="#A1A1AA", width=1, dash="dot"),
                        fill="tonexty",
                        fillcolor="rgba(161, 161, 170, 0.08)",
                    ),
                    row=1,
                    col=1,
                )

            vol_colors = np.where(tech["Close"] >= tech["Open"], "#10B981", "#EF4444").tolist()
            fig.add_trace(
                go.Bar(x=tech["Date"], y=tech["Volume"], name="Volume", marker_color=vol_colors, showlegend=False),
                row=2,
                col=1,
            )
            hist_colors = np.where(tech["MACD_Hist"] >= 0, "#10B981", "#EF4444").tolist()
            fig.add_trace(
                go.Bar(x=tech["Date"], y=tech["MACD_Hist"], name="MACD Hist", marker_color=hist_colors, showlegend=False),
                row=3,
                col=1,
            )
            fig.add_trace(
                go.Scatter(x=tech["Date"], y=tech["MACD"], mode="lines", name="MACD", line=dict(color="#141414", width=1.5)),
                row=3,
                col=1,
            )
            fig.add_trace(
                go.Scatter(x=tech["Date"], y=tech["MACD_Signal"], mode="lines", name="Signal (9)", line=dict(color="#D97706", width=1.4)),
                row=3,
                col=1,
            )

            style_plotly_fig(fig, height=620, show_legend=True)
            fig.update_layout(xaxis_rangeslider_visible=False, hovermode="x unified")
            fig.update_yaxes(title_text="Giá (VND)", row=1, col=1)
            fig.update_yaxes(title_text="KLGD", row=2, col=1)
            fig.update_yaxes(title_text="MACD", row=3, col=1)
            st.plotly_chart(
                fig,
                width="stretch",
                alt=f"Biểu đồ kỹ thuật nến Nhật, trung bình động, Bollinger, khối lượng và MACD của {ticker}",
            )

        st.space("small")
        with st.container(border=True):
            render_section_heading("20 phiên giao dịch gần nhất", f"Bảng dữ liệu OHLCV và GTGD của mã {ticker}.")
            last20 = tech.tail(20).sort_values("Date", ascending=False).copy()
            tbl = pd.DataFrame({
                "Ngày": last20["Date"].dt.strftime("%d/%m/%Y"),
                "Mở cửa": (last20["Open"] * CAFEF_PRICE_MULTIPLIER).round(0),
                "Cao nhất": (last20["High"] * CAFEF_PRICE_MULTIPLIER).round(0),
                "Thấp nhất": (last20["Low"] * CAFEF_PRICE_MULTIPLIER).round(0),
                "Đóng cửa": (last20["Close"] * CAFEF_PRICE_MULTIPLIER).round(0),
                "% Thay đổi": last20["Change_Pct"].round(2),
                "KLGD": last20["Volume"].round(0),
                "GTGD (Tỷ)": last20["GTGD_Ty_VND"].round(2),
            })
            st.dataframe(
                tbl,
                hide_index=True,
                width="stretch",
                alt=f"Bảng 20 phiên OHLCV gần nhất của mã {ticker}",
                column_config={
                    "Mở cửa": st.column_config.NumberColumn(format="%,.0f"),
                    "Cao nhất": st.column_config.NumberColumn(format="%,.0f"),
                    "Thấp nhất": st.column_config.NumberColumn(format="%,.0f"),
                    "Đóng cửa": st.column_config.NumberColumn(format="%,.0f"),
                    "% Thay đổi": st.column_config.NumberColumn(format="%+.2f%%"),
                    "KLGD": st.column_config.NumberColumn(format="%,.0f"),
                    "GTGD (Tỷ)": st.column_config.NumberColumn(format="%,.2f"),
                },
            )

# ==============================================================================
# TAB 2: RETURN DISTRIBUTION, DRAWDOWN & VOLATILITY
# ==============================================================================
if tab_risk.open:
    with tab_risk:
        left_r, right_r = st.columns(2, gap="large")
        with left_r:
            with st.container(border=True):
                render_section_heading(
                    f"Sụt giảm từ đỉnh (Drawdown %) · {ticker}",
                    f"Max Drawdown trong kỳ: {risk['max_drawdown_pct']:.2f}%",
                )
                dd_fig = go.Figure()
                dd_fig.add_trace(
                    go.Scatter(
                        x=tech["Date"],
                        y=tech["Drawdown_Pct"],
                        mode="lines",
                        name="Drawdown %",
                        line=dict(color="#DC2626", width=1.8),
                        fill="tozeroy",
                        fillcolor="rgba(220, 38, 38, 0.12)",
                    )
                )
                style_plotly_fig(dd_fig, height=340, show_legend=False)
                dd_fig.update_layout(yaxis_title="Drawdown (%)", hovermode="x unified")
                st.plotly_chart(
                    dd_fig,
                    width="stretch",
                    alt=f"Biểu đồ sụt giảm từ đỉnh Drawdown của mã {ticker}",
                )

        with right_r:
            with st.container(border=True):
                render_section_heading(
                    f"Biến động năm hóa 20 phiên (%) · {ticker}",
                    "Độ lệch chuẩn lợi suất 20 phiên nhân căn bậc hai 252.",
                )
                vol_fig = go.Figure()
                vol_fig.add_trace(
                    go.Scatter(
                        x=tech["Date"],
                        y=tech["Volatility_20_Ann_Pct"],
                        mode="lines",
                        name="Volatility 20D (%)",
                        line=dict(color="#141414", width=2),
                        fill="tozeroy",
                        fillcolor="rgba(16, 185, 129, 0.12)",
                    )
                )
                style_plotly_fig(vol_fig, height=340, show_legend=False)
                vol_fig.update_layout(yaxis_title="Biến động (%/năm)", hovermode="x unified")
                st.plotly_chart(
                    vol_fig,
                    width="stretch",
                    alt=f"Biến động năm hóa 20 phiên của mã {ticker}",
                )

        st.space("small")
        with st.container(border=True):
            render_section_heading(
                f"Phân phối lợi suất ngày · {ticker}",
                "Thay đổi Close giữa hai phiên quan sát liên tiếp; vạch đứt đánh dấu VaR 95% (phân vị 5%).",
            )
            rets_pct = (tech["Return_1"].replace([np.inf, -np.inf], np.nan).dropna() * 100.0)
            if len(rets_pct):
                hist_fig = px.histogram(
                    rets_pct,
                    x="Return_1",
                    nbins=45,
                    marginal="box",
                    color_discrete_sequence=["#18181B"],
                    labels={"Return_1": "Lợi suất ngày (%)"},
                )
                if pd.notna(risk["var_95_pct"]):
                    hist_fig.add_vline(
                        x=risk["var_95_pct"],
                        line_dash="dash",
                        line_color="#DC2626",
                        annotation_text=f"VaR 95%: {risk['var_95_pct']:.2f}%",
                    )
                style_plotly_fig(hist_fig, height=360, show_legend=False)
                st.plotly_chart(
                    hist_fig,
                    width="stretch",
                    alt=f"Biểu đồ phân phối lợi suất theo phiên của mã {ticker}",
                )
            else:
                st.warning("Không đủ quan sát để tạo phân phối lợi suất.")

# ==============================================================================
# TAB 3: CROSS-TICKER PERFORMANCE & RETURN CORRELATION
# ==============================================================================
if tab_compare.open:
    with tab_compare:
        default_peers = [t for t in [ticker, "FPT", "HPG", "MWG", "VNM"] if t in tickers]
        default_peers = list(dict.fromkeys(default_peers))[:4]
        if len(default_peers) < 2:
            default_peers = tickers[: min(4, len(tickers))]

        with st.container(border=True):
            render_section_heading(
                "So sánh hiệu suất tương đối (Chuẩn hóa gốc 100) & Tương quan danh mục",
                "Chọn từ 2 đến 6 cổ phiếu để so sánh sức mạnh giá và mức độ tương quan lợi suất ngày.",
            )
            selected_peers = st.multiselect(
                "Nhóm cổ phiếu so sánh",
                tickers,
                default=default_peers,
                max_selections=6,
                key="eda_compare_tickers",
            )

        if len(selected_peers) < 2:
            st.info("Hãy chọn ít nhất 2 mã cổ phiếu để so sánh hiệu suất và ma trận tương quan.")
        else:
            norm_long, ret_corr = compute_cross_ticker_comparison(df, selected_peers, days=days)
            c_perf, c_corr = st.columns([1.45, 1], gap="large")
            with c_perf:
                with st.container(border=True):
                    render_section_heading(
                        "Đường hiệu suất chuẩn hóa (Base = 100)",
                        f"Đo lường tăng trưởng giả định từ đầu khung {period.lower()}.",
                    )
                    perf_fig = px.line(
                        norm_long,
                        x="Date",
                        y="Index_100",
                        color="Ticker",
                        color_discrete_sequence=["#141414", "#10B981", "#2563EB", "#D97706", "#7C3AED", "#DC2626"],
                        labels={"Index_100": "Chỉ số (Gốc = 100)", "Date": "", "Ticker": "Mã CP"},
                    )
                    perf_fig.update_traces(line_width=2)
                    style_plotly_fig(perf_fig, height=400, show_legend=True)
                    perf_fig.update_layout(hovermode="x unified")
                    st.plotly_chart(
                        perf_fig,
                        width="stretch",
                        alt="Biểu đồ so sánh hiệu suất giá chuẩn hóa về gốc 100 của nhóm cổ phiếu được chọn",
                    )
            with c_corr:
                with st.container(border=True):
                    render_section_heading(
                        "Tương quan lợi suất ngày (Pearson)",
                        "Hệ số gần 0 giúp phân tán rủi ro danh mục tốt hơn.",
                    )
                    corr_fig = px.imshow(
                        ret_corr,
                        text_auto=".2f",
                        color_continuous_scale=["#DC2626", "#F7F7F5", "#10B981"],
                        zmin=-1,
                        zmax=1,
                        aspect="auto",
                    )
                    style_plotly_fig(corr_fig, height=400, show_legend=False)
                    st.plotly_chart(
                        corr_fig,
                        width="stretch",
                        alt="Ma trận tương quan lợi suất ngày giữa các cổ phiếu được chọn",
                    )

# ==============================================================================
# TAB 4: CONDITIONAL RISK FEATURES FOR CLUSTERING
# ==============================================================================
if tab_features.open:
    with tab_features:
        with st.container(border=True):
            render_section_heading(
                "Ma trận đặc trưng có điều kiện",
                "Đặc trưng tổng hợp theo mã phục vụ thí nghiệm phân cụm.",
            )
            try:
                features, sensitivity, diag = build_conditional_features_cached()
                st.metric("Số mã có thể tạo đặc trưng", len(features))
                st.dataframe(
                    features,
                    hide_index=True,
                    width="stretch",
                    alt="Bảng đặc trưng rủi ro và lợi suất có điều kiện theo từng mã cổ phiếu",
                )
                st.download_button(
                    "Tải đặc trưng CSV",
                    features.to_csv(index=False).encode("utf-8-sig"),
                    "features_conditional.csv",
                    "text/csv",
                    icon=":material/download:",
                )
                st.space("small")
                render_section_heading("Phân tích độ nhạy", "Loại trừ các phiên có cờ OHLC hoặc |return| ≥ 10% khỏi bản tóm tắt.")
                st.dataframe(
                    sensitivity,
                    hide_index=True,
                    width="stretch",
                    alt="Bảng phân tích độ nhạy đặc trưng sau khi lọc ngoại lệ",
                )
                st.caption(
                    f"{diag['return_rows']:,} return kề hợp lệ · "
                    f"{diag['gap_skipped_pairs']:,} cặp bị bỏ qua do khoảng trống."
                )
            except Exception as exc:
                st.error(f"Không thể tạo đặc trưng: {exc}")

st.caption("Biểu đồ chỉ dùng dữ liệu có trong file Processed/Staging; không nội suy và không tạo dữ liệu mẫu.")
