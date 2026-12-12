from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from src.dashboard_ui import (
    render_empty_panel,
    render_kpi_grid,
    render_page_header,
    render_section_heading,
    render_segmented_bar,
    style_plotly_fig,
)
from src.data.cache import load_processed_cached

render_page_header(
    "RECORDS / DATA QUALITY",
    "Chất lượng dữ liệu",
    "Kiểm tra độ đầy đủ, tính nhất quán OHLC và các điểm cần rà soát trước khi diễn giải kết quả mô hình.",
)

try:
    df = load_processed_cached()
except (FileNotFoundError, ValueError, OSError) as exc:
    render_empty_panel("Chưa đọc được dữ liệu Processed", str(exc))
    st.stop()

df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
numeric = df[["Open", "High", "Low", "Close", "Volume"]].apply(pd.to_numeric, errors="coerce")
missing = df.isna().sum().rename("Missing").reset_index().rename(columns={"index": "Trường"})
dup_mask = df.duplicated(["Ticker", "Date"], keep=False)
bad_ohlc = (
    (numeric["High"] < numeric["Open"])
    | (numeric["High"] < numeric["Close"])
    | (numeric["Low"] > numeric["Open"])
    | (numeric["Low"] > numeric["Close"])
).fillna(False)
neg_volume = (numeric["Volume"] < 0).fillna(False)

total_cells = max(df.shape[0] * df.shape[1], 1)
missing_cells = int(df.isna().sum().sum())
completeness_pct = (1.0 - missing_cells / total_cells) * 100.0
clean_rows = int((~dup_mask & ~bad_ohlc & ~neg_volume).sum())
flagged_rows = len(df) - clean_rows

render_kpi_grid([
    {
        "icon": "database",
        "label": "Tổng bản ghi",
        "value": f"{len(df):,}",
        "delta": f"{df['Ticker'].nunique()} mã",
        "delta_tone": "neu",
        "caption": "trong bộ Processed",
    },
    {
        "icon": "shield",
        "label": "Độ đầy đủ dữ liệu",
        "value": f"{completeness_pct:.2f}%",
        "delta": f"{clean_rows:,} dòng sạch",
        "delta_tone": "pos",
        "caption": "không vi phạm OHLC/trùng",
        "variant": "mint",
    },
    {
        "icon": "activity",
        "label": "Ô giá trị thiếu",
        "value": f"{missing_cells:,}",
        "caption": f"trên {total_cells:,} ô dữ liệu",
    },
    {
        "icon": "layers",
        "label": "Cờ cần rà soát",
        "value": f"{int(bad_ohlc.sum()) + int(dup_mask.sum()):,}",
        "delta": f"{int(bad_ohlc.sum())} OHLC · {int(dup_mask.sum())} trùng",
        "delta_tone": "neg" if (bad_ohlc.any() or dup_mask.any()) else "pos",
        "caption": "",
    },
])

q = pd.DataFrame([
    {
        "Kiểm tra": "Missing values",
        "Số lượng": missing_cells,
        "Diễn giải": "Ô thiếu; xem chi tiết theo cột bên dưới.",
    },
    {
        "Kiểm tra": "Duplicate Ticker-Date",
        "Số lượng": int(dup_mask.sum()),
        "Diễn giải": "Các dòng thuộc khóa mã-ngày trùng; cần đối chiếu.",
    },
    {
        "Kiểm tra": "OHLC range flags",
        "Số lượng": int(bad_ohlc.sum()),
        "Diễn giải": "Open/Close nằm ngoài High-Low hoặc High/Low không nhất quán.",
    },
    {
        "Kiểm tra": "Volume âm",
        "Số lượng": int(neg_volume.sum()),
        "Diễn giải": "Volume âm là bất thường cần kiểm tra.",
    },
])

top_left, top_right = st.columns([1.3, 1], gap="large")
with top_left:
    with st.container(border=True):
        render_section_heading(
            "Tỷ lệ bản ghi đạt chuẩn",
            "Phân bổ bản ghi vượt qua toàn bộ kiểm tra cơ bản so với các bản ghi gắn cờ.",
            stat=f"{(clean_rows / max(len(df), 1)) * 100:.2f}%",
        )
        render_segmented_bar(
            segments=[
                ("Đạt kiểm tra", clean_rows, "#F15A29"),
                ("Gắn cờ OHLC", int(bad_ohlc.sum()), "#10B981"),
                ("Trùng / Volume âm", int(dup_mask.sum()) + int(neg_volume.sum()), "#F59E0B"),
            ],
            legend_rows=[
                ("Bản ghi đạt chuẩn", f"{clean_rows:,}", "#F15A29"),
                ("Vi phạm OHLC", f"{int(bad_ohlc.sum()):,}", "#10B981"),
                ("Khóa mã-ngày trùng", f"{int(dup_mask.sum()):,}", "#F59E0B"),
                ("Volume âm", f"{int(neg_volume.sum()):,}", "#DC2626"),
            ],
        )
        st.space("small")
        st.dataframe(
            q,
            hide_index=True,
            width="stretch",
            alt="Bảng tóm tắt số lượng lỗi và cảnh báo chất lượng dữ liệu",
        )

with top_right:
    with st.container(border=True):
        render_section_heading(
            "Giá trị thiếu theo trường",
            "Kiểm tra số lượng ô trống trên từng cột dữ liệu.",
        )
        st.dataframe(
            missing,
            hide_index=True,
            width="stretch",
            alt="Số lượng giá trị thiếu theo từng trường dữ liệu",
        )
        st.download_button(
            "Tải báo cáo kiểm tra nhanh CSV",
            q.to_csv(index=False).encode("utf-8-sig"),
            "data_quality_summary.csv",
            "text/csv",
            icon=":material/download:",
            width="stretch",
        )

st.space("small")

cov_col, vol_col = st.columns([1, 1], gap="large")
with cov_col:
    with st.container(border=True):
        render_section_heading(
            "Độ phủ theo mã",
            "Số dòng trong dữ liệu hiện có; không tự kết luận phiên thiếu nếu chưa có lịch giao dịch chuẩn.",
        )
        coverage = df.groupby("Ticker").size().sort_values().reset_index(name="Số quan sát")
        fig = px.bar(
            coverage,
            x="Số quan sát",
            y="Ticker",
            orientation="h",
            color="Số quan sát",
            color_continuous_scale=["#FFE4DA", "#FF7B52", "#F15A29", "#18181B"],
        )
        fig.update_traces(marker_cornerradius=4)
        style_plotly_fig(fig, height=540, show_legend=False)
        fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(
            fig,
            width="stretch",
            alt="Biểu đồ thanh ngang số lượng quan sát lịch sử theo từng mã cổ phiếu",
        )

with vol_col:
    with st.container(border=True):
        render_section_heading(
            "Phân phối khối lượng giao dịch",
            "Biểu đồ hộp (boxplot) của Volume theo mã để phát hiện ngoại lệ.",
        )
        fig_box = px.box(
            df,
            x="Ticker",
            y="Volume",
            points=False,
            color_discrete_sequence=["#F15A29"],
        )
        style_plotly_fig(fig_box, height=540, show_legend=False)
        fig_box.update_xaxes(tickangle=-90)
        st.plotly_chart(
            fig_box,
            width="stretch",
            alt="Biểu đồ boxplot phân phối khối lượng giao dịch theo từng mã cổ phiếu",
        )

if bad_ohlc.any():
    with st.container(border=True):
        st.warning(
            f"Phát hiện {int(bad_ohlc.sum())} dòng vi phạm quan hệ OHLC theo phép kiểm tra hiện tại. "
            "Giữ nguyên dữ liệu nguồn; không tự động xóa/sửa.",
            icon=":material/warning:",
        )
        cols = [
            col
            for col in ["Ticker", "Date", "Open", "High", "Low", "Close", "Data_Quality_Flag", "Source_File", "Source_Row"]
            if col in df
        ]
        st.dataframe(
            df.loc[bad_ohlc, cols],
            hide_index=True,
            width="stretch",
            alt="Chi tiết các bản ghi vi phạm quan hệ giá OHLC",
        )

if dup_mask.any():
    with st.expander("Xem các khóa mã-ngày trùng", icon=":material/content_copy:"):
        st.dataframe(
            df.loc[dup_mask].sort_values(["Ticker", "Date"]),
            hide_index=True,
            width="stretch",
            alt="Danh sách các bản ghi bị trùng khóa Ticker và Date",
        )

st.caption(
    "Các cờ thống kê không tự động chứng minh dữ liệu sai. Cần xác minh nguồn, price basis, "
    "corporate actions, đơn vị Volume và lịch giao dịch trước khi diễn giải mức rủi ro."
)
