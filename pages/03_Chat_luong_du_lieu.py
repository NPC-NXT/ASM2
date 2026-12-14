from __future__ import annotations

import pandas as pd
import streamlit as st

from src.dashboard_ui import (
    render_empty_panel,
    render_kpi_grid,
    render_page_header,
    render_section_heading,
    render_segmented_bar,
)
from src.data.cache import load_processed_cached
from src.echarts_charts import render_echarts_bar, render_echarts_boxplot
from src.i18n import tr

_prefs = st.session_state.get("user_prefs") or {}
_lang = "en" if str(_prefs.get("language", "vi")).lower() == "en" else "vi"

render_page_header(
    "RECORDS / DATA QUALITY",
    tr("Chất lượng dữ liệu", "Data Quality", _lang),
    tr(
        "Kiểm tra độ đầy đủ, tính nhất quán OHLC và các điểm cần rà soát trước khi diễn giải kết quả mô hình.",
        "Inspect completeness, OHLC consistency, and anomalies before interpreting analytical models.",
        _lang,
    ),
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
        "label": tr("Tổng bản ghi", "Total rows", _lang),
        "value": f"{len(df):,}",
        "delta": tr(f"{df['Ticker'].nunique()} mã", f"{df['Ticker'].nunique()} stocks", _lang),
        "delta_tone": "neu",
        "caption": tr("trong bộ Processed", "in Processed dataset", _lang),
    },
    {
        "icon": "shield",
        "label": tr("Độ đầy đủ dữ liệu", "Data completeness", _lang),
        "value": f"{completeness_pct:.2f}%",
        "delta": tr(f"{clean_rows:,} dòng sạch", f"{clean_rows:,} clean rows", _lang),
        "delta_tone": "pos",
        "caption": tr("không vi phạm OHLC/trùng", "valid OHLC & unique keys", _lang),
        "variant": "mint",
    },
    {
        "icon": "activity",
        "label": tr("Ô giá trị thiếu", "Missing cells", _lang),
        "value": f"{missing_cells:,}",
        "caption": tr(f"trên {total_cells:,} ô dữ liệu", f"out of {total_cells:,} cells", _lang),
    },
    {
        "icon": "layers",
        "label": tr("Cờ cần rà soát", "Review flags", _lang),
        "value": f"{int(bad_ohlc.sum()) + int(dup_mask.sum()):,}",
        "delta": tr(f"{int(bad_ohlc.sum())} OHLC · {int(dup_mask.sum())} trùng", f"{int(bad_ohlc.sum())} OHLC · {int(dup_mask.sum())} dup", _lang),
        "delta_tone": "neg" if (bad_ohlc.any() or dup_mask.any()) else "pos",
        "caption": "",
    },
])

q = pd.DataFrame([
    {
        tr("Kiểm tra", "Check", _lang): "Missing values",
        tr("Số lượng", "Count", _lang): missing_cells,
        tr("Diễn giải", "Details", _lang): tr("Ô thiếu; xem chi tiết theo cột bên dưới.", "Missing cells; see column breakdown below.", _lang),
    },
    {
        tr("Kiểm tra", "Check", _lang): "Duplicate Ticker-Date",
        tr("Số lượng", "Count", _lang): int(dup_mask.sum()),
        tr("Diễn giải", "Details", _lang): tr("Các dòng thuộc khóa mã-ngày trùng; cần đối chiếu.", "Duplicate Ticker+Date pairs requiring review.", _lang),
    },
    {
        tr("Kiểm tra", "Check", _lang): "OHLC range flags",
        tr("Số lượng", "Count", _lang): int(bad_ohlc.sum()),
        tr("Diễn giải", "Details", _lang): tr("Open/Close nằm ngoài High-Low hoặc High/Low không nhất quán.", "Open/Close outside High-Low range.", _lang),
    },
    {
        tr("Kiểm tra", "Check", _lang): tr("Volume âm", "Negative Volume", _lang),
        tr("Số lượng", "Count", _lang): int(neg_volume.sum()),
        tr("Diễn giải", "Details", _lang): tr("Volume âm là bất thường cần kiểm tra.", "Negative trading volume anomaly.", _lang),
    },
])

top_left, top_right = st.columns([1.3, 1], gap="large")
with top_left:
    with st.container(border=True):
        render_section_heading(
            tr("Tỷ lệ bản ghi đạt chuẩn", "Clean Record Ratio", _lang),
            tr("Phân bổ bản ghi vượt qua toàn bộ kiểm tra cơ bản so với các bản ghi gắn cờ.", "Share of rows passing checks vs flagged records.", _lang),
            stat=f"{(clean_rows / max(len(df), 1)) * 100:.2f}%",
        )
        render_segmented_bar(
            segments=[
                (tr("Đạt kiểm tra", "Passed", _lang), clean_rows, "#F15A29"),
                (tr("Gắn cờ OHLC", "OHLC Flagged", _lang), int(bad_ohlc.sum()), "#10B981"),
                (tr("Trùng / Volume âm", "Dup / Neg Vol", _lang), int(dup_mask.sum()) + int(neg_volume.sum()), "#F59E0B"),
            ],
            legend_rows=[
                (tr("Bản ghi đạt chuẩn", "Clean records", _lang), f"{clean_rows:,}", "#F15A29"),
                (tr("Vi phạm OHLC", "OHLC violations", _lang), f"{int(bad_ohlc.sum()):,}", "#10B981"),
                (tr("Khóa mã-ngày trùng", "Duplicate keys", _lang), f"{int(dup_mask.sum()):,}", "#F59E0B"),
                (tr("Volume âm", "Negative volume", _lang), f"{int(neg_volume.sum()):,}", "#DC2626"),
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
            tr("Giá trị thiếu theo trường", "Missing Values by Column", _lang),
            tr("Kiểm tra số lượng ô trống trên từng cột dữ liệu.", "Empty cell count across dataset fields.", _lang),
        )
        st.dataframe(
            missing,
            hide_index=True,
            width="stretch",
            alt="Số lượng giá trị thiếu theo từng trường dữ liệu",
        )
        st.download_button(
            tr("Tải báo cáo kiểm tra nhanh CSV", "Download quality summary CSV", _lang),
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
            tr("Độ phủ theo mã", "Observations by Ticker", _lang),
            tr("Số dòng trong dữ liệu hiện có; không tự kết luận phiên thiếu nếu chưa có lịch giao dịch chuẩn.", "Row count per stock in active research dataset.", _lang),
        )
        obs_col = tr("Số quan sát", "Observations", _lang)
        coverage = df.groupby("Ticker").size().sort_values().reset_index(name=obs_col)
        n_cov = len(coverage)
        bar_cols = ["#F15A29" if i >= n_cov - 5 else "#18181B" for i in range(n_cov)]
        render_echarts_bar(
            coverage,
            category_col="Ticker",
            value_col=obs_col,
            horizontal=True,
            colors=bar_cols,
            height=max(540, 48 + 14 * n_cov),
            x_title=obs_col,
            value_name=obs_col,
            value_formatter="%,d",
            alt="Biểu đồ thanh ngang số lượng quan sát lịch sử theo từng mã cổ phiếu",
            key="dq_coverage_bar",
        )

with vol_col:
    with st.container(border=True):
        render_section_heading(
            tr("Phân phối khối lượng giao dịch", "Volume Distribution", _lang),
            tr("Biểu đồ hộp (boxplot) của Volume theo mã để phát hiện ngoại lệ.", "Volume boxplot by ticker to spot outliers.", _lang),
        )
        render_echarts_boxplot(
            df,
            category_col="Ticker",
            value_col="Volume",
            height=max(540, 48 + 14 * n_cov),
            alt="Biểu đồ boxplot phân phối khối lượng giao dịch theo từng mã cổ phiếu",
            key="dq_volume_boxplot",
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
