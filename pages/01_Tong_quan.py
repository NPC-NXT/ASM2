from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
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
    style_plotly_fig,
)
from src.data.cache import load_processed_cached
from src.data.universe import RESEARCH_TICKERS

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

    hdr_left, hdr_right = st.columns([2.2, 1.15], vertical_alignment="bottom")
    with hdr_left:
        total_symbols = int(df["Ticker"].nunique())
        total_rows = len(df)
        pos_all = int((latest["Change %"] > 0.05).sum())
        render_page_header(
            "WORKSPACE / OVERVIEW",
            "Tổng quan thị trường HOSE",
            f"Theo dõi {total_symbols} mã cổ phiếu tiêu biểu, diễn biến giá đóng cửa và độ phủ dữ liệu nghiên cứu.",
            eyebrow=f"Phiên {latest_date:%d/%m/%Y} · Dữ liệu CafeF",
        )
    with hdr_right:
        selected = st.selectbox(
            "Lọc mã theo dõi",
            ["Tất cả"] + tickers,
            key="overview_symbol",
        )

    window = st.session_state.get("global_horizon", "1 năm")
    if "topbar_horizon" not in st.session_state:
        window = st.segmented_control(
            "Khoảng thời gian",
            ["6 tháng", "1 năm", "Toàn bộ"],
            default=window,
            selection_mode="single",
            key="overview_window",
        ) or "1 năm"

    days = {"6 tháng": 183, "1 năm": 365, "Toàn bộ": None}.get(window, 365)
    view = df if days is None else df[df["Date"] >= latest_date - pd.Timedelta(days=days)]
    if selected != "Tất cả":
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

    # Signature Verity V14 Sunset-Coral Hero Card with animated count-up & glass chips
    render_hero_card(
        badge=f"Tâm điểm phiên HOSE · {latest_date:%d/%m/%Y}",
        headline=f"{est_val_ty:,.1f} tỷ đ",
        subtitle=(
            f"Tổng giá trị giao dịch ước tính phiên gần nhất ({selected}) · "
            f"Biến động bình quân {avg_move:+.2f}% trên {len(latest_view)} mã."
        ),
        chips=[
            ("Khối lượng khớp", f"{total_vol / 1e6:,.1f}M cp"),
            ("Số mã tăng giá", f"{n_up} mã"),
            ("Bản ghi lịch sử", f"{total_rows:,}"),
        ],
        progress_pct=breadth_pct,
        progress_label=f"Độ rộng tăng giá phiên cuối ({n_up}/{len(latest_view)} mã)",
    )

    # 4-Column Bento KPI Strip (vibrant colored icon chips + smooth count-up)
    render_kpi_grid([
        {
            "icon": "layers",
            "label": "Mã cổ phiếu theo dõi",
            "value": f"{total_symbols:,}",
            "delta": f"{len(RESEARCH_TICKERS)} universe",
            "delta_tone": "neu",
            "caption": "HOSE research",
        },
        {
            "icon": "database",
            "label": "Quan sát khung lọc",
            "value": f"{len(view):,}",
            "delta": window,
            "delta_tone": "neu",
            "caption": "dòng OHLCV",
        },
        {
            "icon": "trending",
            "label": "Biến động bình quân",
            "value": f"{avg_move:+.2f}%",
            "delta": f"{n_up} tăng · {n_down} giảm",
            "delta_tone": "pos" if avg_move >= 0 else "neg",
            "caption": "",
        },
        {
            "icon": "calendar",
            "label": "Phiên cập nhật cuối",
            "value": f"{latest_date:%d/%m/%Y}",
            "delta": f"{breadth_pct:.0f}% tăng",
            "delta_tone": "pos" if breadth_pct >= 50 else "neu",
            "caption": "",
        },
    ])

    # Main Split Row: Market Breadth + Sunset-Coral Trendline (left) | Top Movers (right)
    left, right = st.columns([1.6, 1], gap="large")
    with left:
        with st.container(border=True):
            render_section_heading(
                "Độ rộng thị trường & xu hướng Close",
                "Tỷ trọng mã tăng/đi ngang/giảm phiên cuối và diễn biến trung vị giá đóng cửa.",
                stat=f"{breadth_pct:.0f}%",
            )
            render_segmented_bar(
                segments=[
                    ("Tăng giá", n_up, "#F15A29"),
                    ("Đi ngang", n_flat, "#10B981"),
                    ("Giảm giá", n_down, "#18181B"),
                ],
                legend_rows=[
                    ("Mã tăng giá (> +0.05%)", f"{n_up} mã", "#F15A29"),
                    ("Mã đi ngang (±0.05%)", f"{n_flat} mã", "#10B981"),
                    ("Mã giảm giá (< -0.05%)", f"{n_down} mã", "#18181B"),
                    ("Khối lượng phiên cuối", f"{total_vol / 1e6:,.2f}M cp", "#6366F1"),
                ],
            )
            st.space("small")
            daily = view.groupby("Date", as_index=False)["Close"].median()
            fig = go.Figure()
            fig.add_trace(
                go.Scatter(
                    x=daily["Date"],
                    y=daily["Close"],
                    mode="lines",
                    name="Trung vị Close",
                    line=dict(color="#F15A29", width=2.5),
                    fill="tozeroy",
                    fillcolor="rgba(241, 90, 41, 0.12)",
                    hovertemplate="%{x|%d/%m/%Y}<br>Trung vị Close: <b>%{y:,.2f}</b><extra></extra>",
                )
            )
            style_plotly_fig(fig, height=255, show_legend=False)
            fig.update_layout(hovermode="x unified")
            st.plotly_chart(
                fig,
                width="stretch",
                alt="Diễn biến trung vị giá đóng cửa theo ngày trong khoảng thời gian đã chọn",
            )

    with right:
        with st.container(border=True):
            render_section_heading(
                "Biến động nổi bật",
                "Top cổ phiếu dẫn đầu mức tăng ở phiên gần nhất.",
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
                    "subtitle": f"KL: {float(row.Volume) / 1e6:,.2f}M cp",
                    "badge": f"{chg:+.2f}%",
                    "tone": tone,
                    "metric": f"{float(row.Close):,.2f}",
                })
            render_ranking_list(top_list_rows)

    st.space("small")

    tab_rank, tab_cov, tab_table = st.tabs([
        "Bảng xếp hạng phiên",
        "Độ phủ dữ liệu",
        "Chi tiết cổ phiếu",
    ])

    with tab_rank:
        podium_col, rank_col = st.columns([1, 1.35], gap="large")
        with podium_col:
            with st.container(border=True):
                render_section_heading(
                    "Top 3 dẫn đầu phiên",
                    "Xếp hạng theo mức tăng giá đóng cửa phiên gần nhất.",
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
                    "Xếp hạng biến động",
                    "So sánh top 8 mã có mức tăng/giảm rõ nét nhất trong phiên.",
                )
                full_rank_rows = []
                for row in movers.head(8).itertuples(index=False):
                    chg = float(row._2)
                    tone = "pos" if chg > 0.05 else ("neg" if chg < -0.05 else "neu")
                    full_rank_rows.append({
                        "code": str(row.Ticker),
                        "title": str(row.Ticker),
                        "subtitle": f"Khối lượng {float(row.Volume):,.0f} cp",
                        "badge": f"{chg:+.2f}%",
                        "tone": tone,
                        "metric": f"{float(row.Close):,.2f}",
                    })
                render_ranking_list(full_rank_rows)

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
                    "Tỷ lệ độ phủ theo mã",
                    f"So với mức tối đa {max_sessions:,} phiên trong khung {window.lower()}.",
                )
                ring_rows = []
                for r in cov_stats.head(10).itertuples(index=False):
                    pct = float(r.sessions) / max_sessions * 100.0
                    ring_rows.append({
                        "code": str(r.Ticker),
                        "subtitle": f"Cập nhật {r.last_date:%d/%m/%Y}",
                        "col2": f"{r.first_date:%m/%Y} – {r.last_date:%m/%Y}",
                        "col3": f"{int(r.sessions):,} phiên",
                        "pct": pct,
                    })
                render_attainment_table(ring_rows)

        with cov_right:
            with st.container(border=True):
                render_section_heading(
                    "Top 15 mã nhiều quan sát nhất",
                    "Số phiên lịch sử có mặt trong khoảng thời gian đã chọn.",
                )
                top_cov = cov_stats.head(15).sort_values("sessions", ascending=True).copy()
                bar_colors = [
                    "#F15A29" if i >= len(top_cov) - 3 else "#18181B"
                    for i in range(len(top_cov))
                ]
                bar = go.Figure(
                    go.Bar(
                        x=top_cov["sessions"],
                        y=top_cov["Ticker"],
                        orientation="h",
                        marker=dict(color=bar_colors, cornerradius=6),
                        hovertemplate="Mã %{y}: <b>%{x:,} phiên</b><extra></extra>",
                    )
                )
                style_plotly_fig(bar, height=390, show_legend=False)
                st.plotly_chart(
                    bar,
                    width="stretch",
                    alt="Biểu đồ thanh ngang số phiên quan sát của 15 mã cổ phiếu có độ phủ cao nhất",
                )

    with tab_table:
        with st.container(border=True):
            render_section_heading(
                "Bảng biến động phiên gần nhất",
                "Sắp xếp theo phần trăm thay đổi Close giữa hai phiên quan sát liên tiếp.",
            )
            st.dataframe(
                movers,
                hide_index=True,
                width="stretch",
                alt="Bảng chi tiết giá đóng cửa, biến động phần trăm và khối lượng phiên gần nhất theo mã",
                column_config={
                    "Ticker": st.column_config.TextColumn("Mã CP"),
                    "Close": st.column_config.NumberColumn("Giá đóng cửa", format="%.2f"),
                    "Change %": st.column_config.NumberColumn("Biến động", format="%+.2f%%"),
                    "Volume": st.column_config.NumberColumn("Khối lượng", format=",.0f"),
                },
            )

    st.caption(
        f"Phạm vi bộ dữ liệu: {df.Date.min():%d/%m/%Y} – {df.Date.max():%d/%m/%Y}. "
        "Dữ liệu nguồn được ghi nhận từ CafeF; cần xác minh quyền sử dụng và cơ sở điều chỉnh giá trước khi thương mại hóa."
    )
except (FileNotFoundError, ValueError, OSError, KeyError) as exc:
    render_kpi_grid([
        {"icon": "layers", "label": "Mã trong phạm vi", "value": str(len(RESEARCH_TICKERS)), "caption": "HOSE Universe"},
        {"icon": "database", "label": "Dữ liệu", "value": "Chưa nạp", "caption": "Chờ stock_data_processed.csv"},
        {"icon": "activity", "label": "Mô hình", "value": "Đang chờ", "caption": "Sẵn sàng huấn luyện", "variant": "coral"},
        {"icon": "shield", "label": "Chế độ", "value": "Nghiên cứu", "caption": "Offline / Simulation"},
    ])
    render_empty_panel(
        "Chưa có dữ liệu Processed",
        "Tải stock_data_processed.csv tại trang Dữ liệu. Hệ thống không tự tạo dữ liệu minh họa.",
    )
    st.caption(str(exc))
