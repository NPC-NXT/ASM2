from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from src.dashboard_ui import (
    render_empty_panel,
    render_kpi_grid,
    render_page_header,
    render_section_heading,
)
from src.data.cache import (
    build_conditional_features_cached,
    load_processed_cached,
)
from src.echarts_charts import (
    render_echarts_candlestick,
    render_echarts_heatmap,
    render_echarts_histogram,
    render_echarts_line,
)
from src.features.market_board import (
    CAFEF_PRICE_MULTIPLIER,
    compute_cross_ticker_comparison,
    compute_period_risk_summary,
    compute_ticker_technicals,
)
from src.i18n import tr

_prefs = st.session_state.get("user_prefs") or {}
_lang = "en" if str(_prefs.get("language", "vi")).lower() == "en" else "vi"

render_page_header(
    "INTELLIGENCE / EXPLORATORY ANALYTICS",
    tr("Phân tích kỹ thuật & định lượng", "Technical & Quantitative Analytics", _lang),
    tr(
        "Phân tích biểu đồ nến Nhật, đường trung bình MA, Bollinger, MACD, Drawdown và so sánh tương quan đa cổ phiếu HOSE.",
        "Analyze candlestick charts, Moving Averages, Bollinger Bands, MACD, Drawdown, and cross-stock correlation across HOSE.",
        _lang,
    ),
)

try:
    df = load_processed_cached()
except (FileNotFoundError, ValueError, OSError) as exc:
    render_empty_panel(tr("Chưa có dữ liệu để phân tích", "No dataset available", _lang), str(exc))
    st.stop()

df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
df["Ticker"] = df["Ticker"].astype("string").str.strip().str.upper()
tickers = sorted(df["Ticker"].dropna().astype(str).unique())

# Sync topbar global_horizon cleanly when changed
default_period_map = {
    "6 tháng": tr("6 tháng gần nhất", "Last 6 months", _lang),
    "1 năm": tr("1 năm gần nhất", "Last 1 year", _lang),
    "Toàn bộ": tr("Toàn bộ dữ liệu", "All history", _lang),
}
period_opts = [
    tr("6 tháng gần nhất", "Last 6 months", _lang),
    tr("1 năm gần nhất", "Last 1 year", _lang),
    tr("Toàn bộ dữ liệu", "All history", _lang),
]
global_h = st.session_state.get("global_horizon", "1 năm")
if "eda_period" not in st.session_state or st.session_state.get("_eda_last_global_h") != f"{global_h}_{_lang}":
    st.session_state["eda_period"] = default_period_map.get(global_h, period_opts[1])
    st.session_state["_eda_last_global_h"] = f"{global_h}_{_lang}"

with st.container(border=True):
    c1, c2 = st.columns([1.15, 1.85], vertical_alignment="bottom")
    ticker = c1.selectbox(
        tr("Chọn mã cổ phiếu", "Select ticker", _lang),
        tickers,
        index=tickers.index("FPT") if "FPT" in tickers else 0,
        key="eda_ticker",
    )
    period = (
        c2.segmented_control(
            tr("Khoảng hiển thị", "Display window", _lang),
            period_opts,
            selection_mode="single",
            key="eda_period",
        )
        or period_opts[1]
    )

view_raw = df[df["Ticker"].eq(ticker)].sort_values("Date").copy()
tech_all = compute_ticker_technicals(view_raw, price_multiplier=CAFEF_PRICE_MULTIPLIER)
days_map_bilingual = {
    "6 tháng gần nhất": 183, "Last 6 months": 183,
    "1 năm gần nhất": 365, "Last 1 year": 365,
    "Toàn bộ dữ liệu": None, "All history": None,
}
days = days_map_bilingual.get(period, 365)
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
        "label": tr(f"Giá đóng cửa gần nhất ({ticker})", f"Latest Close ({ticker})", _lang),
        "value": f"{last_close_vnd:,.0f} đ",
        "delta": tr(f"{last_chg_pct:+.2f}% phiên cuối", f"{last_chg_pct:+.2f}% last session", _lang),
        "delta_tone": "pos" if last_chg_pct > 0 else ("neg" if last_chg_pct < 0 else "neu"),
        "caption": tr(f"{len(tech):,} phiên", f"{len(tech):,} sessions", _lang),
    },
    {
        "icon": "trending",
        "label": tr("Hiệu suất tích lũy trong kỳ", "Period Cumulative Return", _lang),
        "value": f"{risk['total_return_pct']:+.2f}%",
        "delta": tr(f"CAGR {risk['cagr_pct']:+.1f}%/năm", f"CAGR {risk['cagr_pct']:+.1f}%/yr", _lang) if pd.notna(risk["cagr_pct"]) else "—",
        "delta_tone": "pos" if risk["total_return_pct"] >= 0 else "neg",
        "caption": period.lower(),
        "variant": "mint",
    },
    {
        "icon": "activity",
        "label": tr("Rủi ro (Biến động & MDD)", "Risk (Volatility & MDD)", _lang),
        "value": tr(f"{risk['ann_vol_pct']:.1f}%/năm", f"{risk['ann_vol_pct']:.1f}%/yr", _lang) if pd.notna(risk["ann_vol_pct"]) else "—",
        "delta": f"MDD {risk['max_drawdown_pct']:.2f}%",
        "delta_tone": "neg" if risk["max_drawdown_pct"] < -10 else "neu",
        "caption": f"Sharpe {risk['sharpe']:.2f}" if pd.notna(risk["sharpe"]) else "Rf = 0%",
    },
    {
        "icon": "database",
        "label": tr("GTGD trung bình / phiên", "Avg Turnover / Session", _lang),
        "value": tr(f"{risk['avg_gtgd_ty']:,.1f} tỷ", f"{risk['avg_gtgd_ty']:,.1f}B VND", _lang),
        "delta": f"VaR 95%: {risk['var_95_pct']:.2f}%" if pd.notna(risk["var_95_pct"]) else None,
        "delta_tone": "neu",
        "caption": tr("Quy đổi từ Close CafeF", "Converted from CafeF Close", _lang),
    },
])

tab_ta, tab_risk, tab_compare, tab_features = st.tabs(
    [
        tr("Biểu đồ kỹ thuật (Nến · MA · MACD)", "Technical Chart (Candles · MA · MACD)", _lang),
        tr("Lợi suất, Rủi ro & Drawdown", "Returns, Risk & Drawdown", _lang),
        tr("So sánh đa mã & Tương quan", "Peer Comparison & Correlation", _lang),
        tr("Đặc trưng rủi ro phân cụm", "Clustering Risk Features", _lang),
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

            ov_specs: list[dict] = []
            if "MA20" in overlays:
                ov_specs.append({"col": "MA20", "name": "MA20", "color": "#2563EB", "width": 1.6})
            if "MA50" in overlays:
                ov_specs.append({"col": "MA50", "name": "MA50", "color": "#D97706", "width": 1.6})
            if "Bollinger (20,2)" in overlays:
                ov_specs.append({"col": "BB_Upper", "name": "BB Trên", "color": "#94A3B8", "width": 1.1, "dash": "dotted"})
                ov_specs.append({"col": "BB_Lower", "name": "BB Dưới", "color": "#94A3B8", "width": 1.1, "dash": "dotted"})

            render_echarts_candlestick(
                tech,
                x_labels=tech["Date"].dt.strftime("%d/%m/%Y").tolist(),
                price_scale=CAFEF_PRICE_MULTIPLIER,
                overlays=ov_specs,
                lower_panel={
                    "title": "MACD",
                    "hist_col": "MACD_Hist",
                    "hist_name": "MACD Hist",
                    "lines": [
                        {"col": "MACD", "name": "MACD", "color": "#14151A", "width": 1.5},
                        {"col": "MACD_Signal", "name": "Signal (9)", "color": "#D97706", "width": 1.4},
                    ],
                },
                price_title=tr("Giá (VND)", "Price (VND)", _lang),
                volume_title=tr("KLGD", "Volume", _lang),
                height=620,
                alt=tr(f"Biểu đồ kỹ thuật nến Nhật, trung bình động, Bollinger, khối lượng và MACD của {ticker}", f"Candlestick, moving averages, Bollinger, volume, and MACD chart for {ticker}", _lang),
                key=f"eda_ta_candle_{ticker}",
            )

        st.space("small")
        with st.container(border=True):
            render_section_heading(
                tr("20 phiên giao dịch gần nhất", "Last 20 trading sessions", _lang),
                tr(f"Bảng dữ liệu OHLCV và GTGD của mã {ticker}.", f"OHLCV and turnover table for {ticker}.", _lang),
            )
            last20 = tech.tail(20).sort_values("Date", ascending=False).copy()
            col_date = tr("Ngày", "Date", _lang)
            col_open = tr("Mở cửa", "Open", _lang)
            col_high = tr("Cao nhất", "High", _lang)
            col_low = tr("Thấp nhất", "Low", _lang)
            col_close = tr("Đóng cửa", "Close", _lang)
            col_chg = tr("% Thay đổi", "% Change", _lang)
            col_vol = tr("KLGD", "Volume", _lang)
            col_val = tr("GTGD (Tỷ)", "Turnover (Bn VND)", _lang)
            tbl = pd.DataFrame({
                col_date: last20["Date"].dt.strftime("%d/%m/%Y"),
                col_open: (last20["Open"] * CAFEF_PRICE_MULTIPLIER).round(0),
                col_high: (last20["High"] * CAFEF_PRICE_MULTIPLIER).round(0),
                col_low: (last20["Low"] * CAFEF_PRICE_MULTIPLIER).round(0),
                col_close: (last20["Close"] * CAFEF_PRICE_MULTIPLIER).round(0),
                col_chg: last20["Change_Pct"].round(2),
                col_vol: last20["Volume"].round(0),
                col_val: last20["GTGD_Ty_VND"].round(2),
            })
            st.dataframe(
                tbl,
                hide_index=True,
                width="stretch",
                alt=tr(f"Bảng 20 phiên OHLCV gần nhất của mã {ticker}", f"Last 20 OHLCV sessions for {ticker}", _lang),
                column_config={
                    col_open: st.column_config.NumberColumn(format="%,.0f"),
                    col_high: st.column_config.NumberColumn(format="%,.0f"),
                    col_low: st.column_config.NumberColumn(format="%,.0f"),
                    col_close: st.column_config.NumberColumn(format="%,.0f"),
                    col_chg: st.column_config.NumberColumn(format="%+.2f%%"),
                    col_vol: st.column_config.NumberColumn(format="%,.0f"),
                    col_val: st.column_config.NumberColumn(format="%,.2f"),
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
                    tr(f"Sụt giảm từ đỉnh (Drawdown %) · {ticker}", f"Drawdown from Peak (%) · {ticker}", _lang),
                    tr(f"Max Drawdown trong kỳ: {risk['max_drawdown_pct']:.2f}%", f"Period Max Drawdown: {risk['max_drawdown_pct']:.2f}%", _lang),
                )
                render_echarts_line(
                    tech,
                    x_col="Date",
                    y_series=[
                        {
                            "col": "Drawdown_Pct",
                            "name": "Drawdown %",
                            "color": "#DC2626",
                            "width": 1.8,
                            "area_color": "rgba(220, 38, 38, 0.14)",
                        }
                    ],
                    height=340,
                    y_title="Drawdown (%)",
                    value_formatter="%.2f",
                    alt=tr(f"Biểu đồ sụt giảm từ đỉnh Drawdown của mã {ticker}", f"Drawdown chart for {ticker}", _lang),
                    key=f"eda_dd_{ticker}",
                )

        with right_r:
            with st.container(border=True):
                render_section_heading(
                    tr(f"Biến động năm hóa 20 phiên (%) · {ticker}", f"20-Session Annualized Volatility (%) · {ticker}", _lang),
                    tr("Độ lệch chuẩn lợi suất 20 phiên nhân căn bậc hai 252.", "20-day return std dev scaled by sqrt(252).", _lang),
                )
                render_echarts_line(
                    tech,
                    x_col="Date",
                    y_series=[
                        {
                            "col": "Volatility_20_Ann_Pct",
                            "name": "Volatility 20D (%)",
                            "color": "#14151A",
                            "width": 2.0,
                            "area_color": "rgba(16, 185, 129, 0.14)",
                        }
                    ],
                    height=340,
                    y_title=tr("Biến động (%/năm)", "Volatility (%/yr)", _lang),
                    value_formatter="%.2f",
                    alt=tr(f"Biến động năm hóa 20 phiên của mã {ticker}", f"20-day annualized volatility for {ticker}", _lang),
                    key=f"eda_vol_{ticker}",
                )

        st.space("small")
        with st.container(border=True):
            render_section_heading(
                tr(f"Phân phối lợi suất ngày · {ticker}", f"Daily Return Distribution · {ticker}", _lang),
                tr(
                    "Thay đổi Close giữa hai phiên quan sát liên tiếp; vạch đứt đánh dấu VaR 95% (phân vị 5%).",
                    "Close-to-Close change across sessions; dashed line marks 95% VaR (5th percentile).",
                    _lang,
                ),
            )
            rets_pct = (tech["Return_1"].replace([np.inf, -np.inf], np.nan).dropna() * 100.0)
            if len(rets_pct):
                var_v = float(risk["var_95_pct"]) if pd.notna(risk["var_95_pct"]) else None
                render_echarts_histogram(
                    rets_pct,
                    bins=40,
                    x_title=tr("Lợi suất ngày (%)", "Daily return (%)", _lang),
                    y_title=tr("Số phiên", "Sessions", _lang),
                    vline_value=var_v,
                    vline_label=f"VaR 95%: {var_v:.2f}%" if var_v is not None else "",
                    height=360,
                    alt=tr(f"Biểu đồ phân phối lợi suất theo phiên của mã {ticker}", f"Daily return distribution for {ticker}", _lang),
                    key=f"eda_hist_{ticker}",
                )
            else:
                st.warning(tr("Không đủ quan sát để tạo phân phối lợi suất.", "Not enough observations for return distribution.", _lang))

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
                tr("So sánh hiệu suất tương đối (Chuẩn hóa gốc 100) & Tương quan danh mục", "Relative Performance (Base 100) & Portfolio Correlation", _lang),
                tr("Chọn từ 2 đến 6 cổ phiếu để so sánh sức mạnh giá và mức độ tương quan lợi suất ngày.", "Pick 2 to 6 stocks to compare normalized price strength and daily return correlation.", _lang),
            )
            selected_peers = st.multiselect(
                tr("Nhóm cổ phiếu so sánh", "Comparison peers", _lang),
                tickers,
                default=default_peers,
                max_selections=6,
                key="eda_compare_tickers",
            )

        if len(selected_peers) < 2:
            st.info(tr("Hãy chọn ít nhất 2 mã cổ phiếu để so sánh hiệu suất và ma trận tương quan.", "Select at least 2 tickers to compare performance and correlation.", _lang))
        else:
            norm_long, ret_corr = compute_cross_ticker_comparison(df, selected_peers, days=days)
            c_perf, c_corr = st.columns([1.45, 1], gap="large")
            with c_perf:
                with st.container(border=True):
                    render_section_heading(
                        tr("Đường hiệu suất chuẩn hóa (Base = 100)", "Normalized Performance Curve (Base = 100)", _lang),
                        tr(f"Đo lường tăng trưởng giả định từ đầu khung {period.lower()}.", f"Normalized performance across {period.lower()} window.", _lang),
                    )
                    wide_perf = (
                        norm_long.pivot(index="Date", columns="Ticker", values="Index_100")
                        .sort_index()
                        .reset_index()
                    )
                    peer_palette = ["#F15A29", "#10B981", "#2563EB", "#D97706", "#7C3AED", "#14151A"]
                    perf_series = [
                        {"col": col, "name": str(col), "color": peer_palette[i % len(peer_palette)], "width": 2.1}
                        for i, col in enumerate(wide_perf.columns[1:])
                    ]
                    render_echarts_line(
                        wide_perf,
                        x_col="Date",
                        y_series=perf_series,
                        height=400,
                        show_legend=True,
                        y_title=tr("Chỉ số (Gốc = 100)", "Index (Base = 100)", _lang),
                        value_formatter="%.2f",
                        alt=tr("Biểu đồ so sánh hiệu suất giá chuẩn hóa về gốc 100 của nhóm cổ phiếu được chọn", "Normalized base-100 performance comparison chart", _lang),
                        key="eda_base100_line",
                    )
            with c_corr:
                with st.container(border=True):
                    render_section_heading(
                        tr("Tương quan lợi suất ngày (Pearson)", "Daily Return Correlation (Pearson)", _lang),
                        tr("Hệ số gần 0 giúp phân tán rủi ro danh mục tốt hơn.", "Coefficients near 0 indicate stronger diversification potential.", _lang),
                    )
                    render_echarts_heatmap(
                        ret_corr,
                        x_labels=[str(c) for c in ret_corr.columns],
                        y_labels=[str(i) for i in ret_corr.index],
                        colors=["#DC2626", "#F7F7F5", "#10B981"],
                        vmin=-1.0,
                        vmax=1.0,
                        decimals=2,
                        height=400,
                        alt=tr("Ma trận tương quan lợi suất ngày giữa các cổ phiếu được chọn", "Daily return Pearson correlation matrix", _lang),
                        key="eda_corr_heatmap",
                    )

# ==============================================================================
# TAB 4: CONDITIONAL RISK FEATURES FOR CLUSTERING
# ==============================================================================
if tab_features.open:
    with tab_features:
        with st.container(border=True):
            render_section_heading(
                tr("Ma trận đặc trưng có điều kiện", "Conditional Feature Matrix", _lang),
                tr("Đặc trưng tổng hợp theo mã phục vụ thí nghiệm phân cụm.", "Per-ticker aggregated features used in clustering experiments.", _lang),
            )
            try:
                features, sensitivity, diag = build_conditional_features_cached()
                st.metric(tr("Số mã có thể tạo đặc trưng", "Feature-ready tickers", _lang), len(features))
                st.dataframe(
                    features,
                    hide_index=True,
                    width="stretch",
                    alt=tr("Bảng đặc trưng rủi ro và lợi suất có điều kiện theo từng mã cổ phiếu", "Conditional return and risk feature matrix by ticker", _lang),
                )
                st.download_button(
                    tr("Tải đặc trưng CSV", "Download features CSV", _lang),
                    features.to_csv(index=False).encode("utf-8-sig"),
                    "features_conditional.csv",
                    "text/csv",
                    icon=":material/download:",
                )
                st.space("small")
                render_section_heading(
                    tr("Phân tích độ nhạy", "Sensitivity analysis", _lang),
                    tr("Loại trừ các phiên có cờ OHLC hoặc |return| ≥ 10% khỏi bản tóm tắt.", "Excludes sessions with OHLC flags or |return| >= 10% from summary metrics.", _lang),
                )
                st.dataframe(
                    sensitivity,
                    hide_index=True,
                    width="stretch",
                    alt=tr("Bảng phân tích độ nhạy đặc trưng sau khi lọc ngoại lệ", "Feature sensitivity analysis after outlier filtering", _lang),
                )
                st.caption(
                    tr(
                        f"{diag['return_rows']:,} return kề hợp lệ · {diag['gap_skipped_pairs']:,} cặp bị bỏ qua do khoảng trống.",
                        f"{diag['return_rows']:,} valid adjacent returns · {diag['gap_skipped_pairs']:,} pairs skipped due to date gaps.",
                        _lang,
                    )
                )
            except Exception as exc:
                st.error(tr(f"Không thể tạo đặc trưng: {exc}", f"Unable to build features: {exc}", _lang))

st.caption(
    tr(
        "Biểu đồ chỉ dùng dữ liệu có trong file Processed/Staging; không nội suy và không tạo dữ liệu mẫu.",
        "Charts strictly use Processed/Staging data; no interpolation or fabricated series.",
        _lang,
    )
)
