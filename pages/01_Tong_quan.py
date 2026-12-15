from __future__ import annotations

import pandas as pd
import streamlit as st

from src.dashboard_ui import (
    render_attainment_table,
    render_empty_panel,
    render_hero_card,
    render_kpi_grid,
    render_page_header,
    render_podium,
    render_ranking_list,
    render_section_heading,
    render_segmented_bar,
)
from src.data.cache import load_processed_cached
from src.data.universe import RESEARCH_TICKERS
from src.echarts_charts import render_echarts_bar, render_echarts_line
from src.i18n import tr
from src.preferences import format_timestamp_display

_prefs = st.session_state.get("user_prefs") or {}
_lang = "en" if str(_prefs.get("language", "vi")).lower() == "en" else "vi"
_tz = str(_prefs.get("timezone", "Asia/Ho_Chi_Minh"))
_dfmt = str(_prefs.get("date_format", "DD/MM/YYYY"))

try:
    df = load_processed_cached()
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df["Close"] = pd.to_numeric(df["Close"], errors="coerce")
    df["Volume"] = pd.to_numeric(df["Volume"], errors="coerce")
    df = df.dropna(subset=["Ticker", "Date", "Close"]).sort_values(["Ticker", "Date"])

    tickers = sorted(df["Ticker"].astype(str).unique())
    latest_date = df["Date"].max()
    latest = df[df["Date"].eq(latest_date)].copy()
    prev_dates = sorted(df["Date"].dropna().unique())
    prev_date = prev_dates[-2] if len(prev_dates) > 1 else None
    prev = df[df["Date"].eq(prev_date)] if prev_date is not None else pd.DataFrame()
    prev_close = prev.set_index("Ticker")["Close"].to_dict() if not prev.empty else {}
    latest["Change %"] = latest.apply(
        lambda r: ((r["Close"] / prev_close.get(r["Ticker"], r["Close"])) - 1) * 100
        if prev_close.get(r["Ticker"], 0)
        else 0.0,
        axis=1,
    )

    all_lbl = tr("Tất cả", "All", _lang)
    hdr_left, hdr_right = st.columns([2.2, 1.15], vertical_alignment="bottom")
    with hdr_left:
        total_symbols = int(df["Ticker"].nunique())
        total_rows = len(df)
        pos_all = int((latest["Change %"] > 0.05).sum())
        session_str = format_timestamp_display(latest_date, tz_name=_tz, date_format=_dfmt, with_time=False)
        render_page_header(
            "WORKSPACE / OVERVIEW",
            tr("Tổng quan thị trường HOSE", "HOSE Market Overview", _lang),
            tr(
                f"Theo dõi {total_symbols} mã cổ phiếu tiêu biểu, diễn biến giá đóng cửa và độ phủ dữ liệu nghiên cứu.",
                f"Track {total_symbols} HOSE stocks, closing price movements, and research dataset coverage.",
                _lang,
            ),
            eyebrow=tr(f"Phiên {session_str} · Dữ liệu CafeF", f"Session {session_str} · CafeF Dataset", _lang),
        )
    with hdr_right:
        selected = st.selectbox(
            tr("Lọc mã theo dõi", "Filter ticker", _lang),
            [all_lbl] + tickers,
            key="overview_symbol",
        )

    window = st.session_state.get("global_horizon", "1 năm")
    if "topbar_horizon_en" not in st.session_state and "topbar_horizon_vi" not in st.session_state:
        win_opts = ["6 months", "1 year", "All"] if _lang == "en" else ["6 tháng", "1 năm", "Toàn bộ"]
        win_rev = {"6 months": "6 tháng", "1 year": "1 năm", "All": "Toàn bộ", "6 tháng": "6 tháng", "1 năm": "1 năm", "Toàn bộ": "Toàn bộ"}
        picked = st.segmented_control(
            tr("Khoảng thời gian", "Time horizon", _lang),
            win_opts,
            default=win_opts[1],
            selection_mode="single",
            key="overview_window",
        )
        if picked:
            window = win_rev.get(picked, "1 năm")

    days = {"6 tháng": 183, "1 năm": 365, "Toàn bộ": None}.get(window, 365)
    win_disp = {"6 tháng": tr("6 tháng", "6 months", _lang), "1 năm": tr("1 năm", "1 year", _lang), "Toàn bộ": tr("Toàn bộ", "All", _lang)}.get(window, window)
    view = df if days is None else df[df["Date"] >= latest_date - pd.Timedelta(days=days)]
    if selected != all_lbl:
        view = view[view["Ticker"].astype(str).eq(selected)]
        latest_view = latest[latest["Ticker"].astype(str).eq(selected)]
    else:
        latest_view = latest

    avg_move = float(latest_view["Change %"].mean()) if not latest_view.empty else 0.0
    n_up = int((latest_view["Change %"] > 0.05).sum()) if not latest_view.empty else 0
    n_down = int((latest_view["Change %"] < -0.05).sum()) if not latest_view.empty else 0
    n_flat = int((latest_view["Change %"].abs() <= 0.05).sum()) if not latest_view.empty else 0
    breadth_pct = (n_up / len(latest_view) * 100.0) if len(latest_view) else 0.0
    total_vol = float(latest_view["Volume"].sum()) if not latest_view.empty else 0.0
    est_val_ty = float((latest_view["Close"] * latest_view["Volume"]).sum()) / 1e6 if not latest_view.empty else 0.0

    # Signature Verity V14 Sunset-Coral Hero Card
    render_hero_card(
        badge=tr(f"Tâm điểm phiên HOSE · {session_str}", f"HOSE Session Spotlight · {session_str}", _lang),
        headline=tr(f"{est_val_ty:,.1f} tỷ đ", f"{est_val_ty:,.1f}B VND", _lang),
        subtitle=tr(
            f"Tổng giá trị giao dịch ước tính phiên gần nhất ({selected}) · Biến động bình quân {avg_move:+.2f}% trên {len(latest_view)} mã.",
            f"Estimated latest-session turnover ({selected}) · Average move {avg_move:+.2f}% across {len(latest_view)} tickers.",
            _lang,
        ),
        chips=[
            (tr("Khối lượng khớp", "Matched volume", _lang), tr(f"{total_vol / 1e6:,.1f}M cp", f"{total_vol / 1e6:,.1f}M sh", _lang)),
            (tr("Số mã tăng giá", "Advancers", _lang), tr(f"{n_up} mã", f"{n_up} stocks", _lang)),
            (tr("Bản ghi lịch sử", "History rows", _lang), f"{total_rows:,}"),
        ],
        progress_pct=breadth_pct,
        progress_label=tr(f"Độ rộng tăng giá phiên cuối ({n_up}/{len(latest_view)} mã)", f"Latest session breadth ({n_up}/{len(latest_view)} stocks)", _lang),
    )

    render_kpi_grid([
        {
            "icon": "layers",
            "label": tr("Mã cổ phiếu theo dõi", "Tracked stocks", _lang),
            "value": f"{total_symbols:,}",
            "delta": f"{len(RESEARCH_TICKERS)} universe",
            "delta_tone": "neu",
            "caption": "HOSE research",
        },
        {
            "icon": "database",
            "label": tr("Quan sát khung lọc", "Filtered rows", _lang),
            "value": f"{len(view):,}",
            "delta": win_disp,
            "delta_tone": "neu",
            "caption": tr("dòng OHLCV", "OHLCV rows", _lang),
        },
        {
            "icon": "trending",
            "label": tr("Biến động bình quân", "Average move", _lang),
            "value": f"{avg_move:+.2f}%",
            "delta": tr(f"{n_up} tăng · {n_down} giảm", f"{n_up} up · {n_down} down", _lang),
            "delta_tone": "pos" if avg_move >= 0 else "neg",
            "caption": "",
        },
        {
            "icon": "calendar",
            "label": tr("Phiên cập nhật cuối", "Latest session", _lang),
            "value": session_str,
            "delta": tr(f"{breadth_pct:.0f}% tăng", f"{breadth_pct:.0f}% up", _lang),
            "delta_tone": "pos" if breadth_pct >= 50 else "neu",
            "caption": "",
        },
    ])

    left, right = st.columns([1.6, 1], gap="large")
    with left:
        with st.container(border=True):
            render_section_heading(
                tr("Độ rộng thị trường & xu hướng Close", "Market Breadth & Close Trend", _lang),
                tr("Tỷ trọng mã tăng/đi ngang/giảm phiên cuối và diễn biến trung vị giá đóng cửa.", "Advancers/flat/decliners split and median Close trend.", _lang),
                stat=f"{breadth_pct:.0f}%",
            )
            render_segmented_bar(
                segments=[
                    (tr("Tăng giá", "Up", _lang), n_up, "#F15A29"),
                    (tr("Đi ngang", "Flat", _lang), n_flat, "#10B981"),
                    (tr("Giảm giá", "Down", _lang), n_down, "#18181B"),
                ],
                legend_rows=[
                    (tr("Mã tăng giá (> +0.05%)", "Gainers (> +0.05%)", _lang), tr(f"{n_up} mã", f"{n_up} stocks", _lang), "#F15A29"),
                    (tr("Mã đi ngang (±0.05%)", "Flat (±0.05%)", _lang), tr(f"{n_flat} mã", f"{n_flat} stocks", _lang), "#10B981"),
                    (tr("Mã giảm giá (< -0.05%)", "Decliners (< -0.05%)", _lang), tr(f"{n_down} mã", f"{n_down} stocks", _lang), "#18181B"),
                    (tr("Khối lượng phiên cuối", "Latest session volume", _lang), tr(f"{total_vol / 1e6:,.2f}M cp", f"{total_vol / 1e6:,.2f}M sh", _lang), "#6366F1"),
                ],
            )
            st.space("small")
            daily = view.groupby("Date", as_index=False)["Close"].median()
            render_echarts_line(
                daily,
                x_col="Date",
                y_series=[
                    {
                        "col": "Close",
                        "name": tr("Trung vị Close", "Median Close", _lang),
                        "color": "#F15A29",
                        "width": 2.5,
                        "area_color": "rgba(241, 90, 41, 0.14)",
                    }
                ],
                height=255,
                show_legend=False,
                value_formatter="%,.2f",
                alt=tr("Diễn biến trung vị giá đóng cửa theo ngày trong khoảng thời gian đã chọn", "Daily median closing price over selected window", _lang),
                key="overview_median_close_chart",
            )

    with right:
        with st.container(border=True):
            render_section_heading(
                tr("Biến động nổi bật", "Top Movers", _lang),
                tr("Top cổ phiếu dẫn đầu mức tăng ở phiên gần nhất.", "Leading gainers in the latest trading session.", _lang),
            )
            movers = latest_view[["Ticker", "Close", "Change %", "Volume"]].copy()
            movers = movers.sort_values("Change %", ascending=False)
            top_list_rows = []
            for row in movers.head(7).itertuples(index=False):
                chg = float(row._2)
                tone = "pos" if chg > 0.05 else ("neg" if chg < -0.05 else "neu")
                top_list_rows.append({
                    "code": str(row.Ticker),
                    "title": str(row.Ticker),
                    "subtitle": f"Vol: {float(row.Volume) / 1e6:,.2f}M" if _lang == "en" else f"KL: {float(row.Volume) / 1e6:,.2f}M cp",
                    "badge": f"{chg:+.2f}%",
                    "tone": tone,
                    "metric": f"{float(row.Close):,.2f}",
                })
            render_ranking_list(top_list_rows)

    st.space("small")

    tab_rank, tab_cov, tab_table = st.tabs(
        [
            tr("Bảng xếp hạng phiên", "Session Leaderboard", _lang),
            tr("Độ phủ dữ liệu", "Data Coverage", _lang),
            tr("Chi tiết cổ phiếu", "Stock Details", _lang),
        ],
        on_change="rerun",
    )

    if tab_rank.open:
      with tab_rank:
        podium_col, rank_col = st.columns([1, 1.35], gap="large")
        with podium_col:
            with st.container(border=True):
                render_section_heading(
                    tr("Top 3 dẫn đầu phiên", "Top 3 Leaders", _lang),
                    tr("Xếp hạng theo mức tăng giá đóng cửa phiên gần nhất.", "Ranked by latest closing price change.", _lang),
                )
                podium_items = []
                for row in movers.head(3).itertuples(index=False):
                    chg = float(row._2)
                    podium_items.append({
                        "code": str(row.Ticker),
                        "title": str(row.Ticker),
                        "subtitle": f"Close {float(row.Close):,.2f} · {float(row.Volume) / 1e6:,.1f}M",
                        "badge": f"{chg:+.2f}%",
                    })
                render_podium(podium_items)

        with rank_col:
            with st.container(border=True):
                render_section_heading(
                    tr("Xếp hạng biến động", "Movement Ranking", _lang),
                    tr("So sánh top 8 mã có mức tăng/giảm rõ nét nhất trong phiên.", "Top 8 stocks by session price change.", _lang),
                )
                full_rank_rows = []
                for row in movers.head(8).itertuples(index=False):
                    chg = float(row._2)
                    tone = "pos" if chg > 0.05 else ("neg" if chg < -0.05 else "neu")
                    full_rank_rows.append({
                        "code": str(row.Ticker),
                        "title": str(row.Ticker),
                        "subtitle": f"Vol {float(row.Volume):,.0f}" if _lang == "en" else f"Khối lượng {float(row.Volume):,.0f} cp",
                        "badge": f"{chg:+.2f}%",
                        "tone": tone,
                        "metric": f"{float(row.Close):,.2f}",
                    })
                render_ranking_list(full_rank_rows)

    if tab_cov.open:
      with tab_cov:
        cov_left, cov_right = st.columns([1.15, 1], gap="large")
        cov_stats = (
            view.groupby("Ticker")
            .agg(
                sessions=("Date", "size"),
                first_date=("Date", "min"),
                last_date=("Date", "max"),
            )
            .reset_index()
            .sort_values("sessions", ascending=False)
        )
        max_sessions = max(int(cov_stats["sessions"].max()), 1) if not cov_stats.empty else 1

        with cov_left:
            with st.container(border=True):
                render_section_heading(
                    tr("Tỷ lệ độ phủ theo mã", "Coverage Ratio by Ticker", _lang),
                    tr(f"So với mức tối đa {max_sessions:,} phiên trong khung {win_disp.lower()}.", f"Relative to max {max_sessions:,} sessions in {win_disp.lower()} window.", _lang),
                )
                ring_rows = []
                for r in cov_stats.head(10).itertuples(index=False):
                    pct = float(r.sessions) / max_sessions * 100.0
                    ring_rows.append({
                        "code": str(r.Ticker),
                        "subtitle": tr(f"Cập nhật {r.last_date:%d/%m/%Y}", f"Updated {r.last_date:%Y-%m-%d}", _lang),
                        "col2": f"{r.first_date:%m/%Y} – {r.last_date:%m/%Y}",
                        "col3": tr(f"{int(r.sessions):,} phiên", f"{int(r.sessions):,} sess.", _lang),
                        "pct": pct,
                    })
                render_attainment_table(ring_rows, language=_lang)

        with cov_right:
            with st.container(border=True):
                render_section_heading(
                    tr("Top 15 mã nhiều quan sát nhất", "Top 15 Tickers by Observations", _lang),
                    tr("Số phiên lịch sử có mặt trong khoảng thời gian đã chọn.", "Historical sessions available in the selected window.", _lang),
                )
                top_cov = cov_stats.head(15).sort_values("sessions", ascending=True).copy()
                bar_colors = [
                    "#F15A29" if i >= len(top_cov) - 3 else "#18181B"
                    for i in range(len(top_cov))
                ]
                render_echarts_bar(
                    top_cov,
                    category_col="Ticker",
                    value_col="sessions",
                    horizontal=True,
                    colors=bar_colors,
                    height=390,
                    value_name=tr("Số phiên", "Sessions", _lang),
                    value_formatter="%,d",
                    alt=tr("Biểu đồ thanh ngang số phiên quan sát của 15 mã cổ phiếu có độ phủ cao nhất", "Horizontal bar chart of top 15 tickers by observation count", _lang),
                    key="overview_top_cov_bar",
                )

    if tab_table.open:
      with tab_table:
        with st.container(border=True):
            render_section_heading(
                tr("Bảng biến động phiên gần nhất", "Latest Session Price Moves", _lang),
                tr("Sắp xếp theo phần trăm thay đổi Close giữa hai phiên quan sát liên tiếp.", "Sorted by Close % change between consecutive sessions.", _lang),
            )
            st.dataframe(
                movers,
                hide_index=True,
                width="stretch",
                alt=tr("Bảng chi tiết giá đóng cửa, biến động phần trăm và khối lượng phiên gần nhất theo mã", "Detailed closing price, percent change, and volume table by ticker", _lang),
                column_config={
                    "Ticker": st.column_config.TextColumn(tr("Mã CP", "Ticker", _lang)),
                    "Close": st.column_config.NumberColumn(tr("Giá đóng cửa", "Close", _lang), format="%.2f"),
                    "Change %": st.column_config.NumberColumn(tr("Biến động", "Change %", _lang), format="%+.2f%%"),
                    "Volume": st.column_config.NumberColumn(tr("Khối lượng", "Volume", _lang), format=",.0f"),
                },
            )

    st.caption(
        tr(
            f"Phạm vi bộ dữ liệu: {df.Date.min():%d/%m/%Y} – {df.Date.max():%d/%m/%Y}. Dữ liệu nguồn từ CafeF; giữ nguyên toàn bộ 43 mã nghiên cứu.",
            f"Dataset range: {df.Date.min():%Y-%m-%d} to {df.Date.max():%Y-%m-%d}. Packaged historical CafeF dataset; all 43 research tickers preserved.",
            _lang,
        )
    )
except (FileNotFoundError, ValueError, OSError, KeyError) as exc:
    render_kpi_grid([
        {"icon": "layers", "label": tr("Mã trong phạm vi", "Tickers in scope", _lang), "value": str(len(RESEARCH_TICKERS)), "caption": "HOSE Universe"},
        {"icon": "database", "label": tr("Dữ liệu", "Data", _lang), "value": tr("Chưa nạp", "Not loaded", _lang), "caption": "stock_data_processed.csv"},
        {"icon": "activity", "label": tr("Mô hình", "Models", _lang), "value": tr("Đang chờ", "Pending", _lang), "caption": "Ready", "variant": "coral"},
        {"icon": "shield", "label": tr("Chế độ", "Mode", _lang), "value": "Research", "caption": "Offline / Simulation"},
    ])
    render_empty_panel(
        tr("Chưa có dữ liệu Processed", "Processed dataset missing", _lang),
        tr("Tải stock_data_processed.csv tại trang Dữ liệu.", "Upload stock_data_processed.csv in Data Manager.", _lang),
    )
    st.caption(str(exc))
