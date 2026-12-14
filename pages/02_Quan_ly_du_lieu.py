from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from src.dashboard_ui import (
    render_empty_panel,
    render_kpi_grid,
    render_page_header,
    render_section_heading,
)
from src.data.cache import clear_data_caches, load_processed_cached
from src.data.research import STAGING_PATH, clear_staging, merge_staging
from src.i18n import tr
from src.data.stock_data import (
    CANONICAL_FIELDS,
    PLANNED_TICKERS,
    StockFileError,
    file_digest,
    read_stock_file,
    save_confirmed_copy,
    save_original_file,
    suggest_column_mapping,
    validate_stock_frame,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
NO_COLUMN = "— Chưa chọn cột —"
USE_TICKER_SELECTION = "Không có cột mã (chọn mã bên dưới)"


def list_local_files(relative_path: str) -> list[dict[str, str | int]]:
    folder = PROJECT_ROOT / relative_path
    if not folder.exists():
        return []
    return [
        {"Tên file": path.name, "Kích thước (byte)": path.stat().st_size}
        for path in sorted(folder.iterdir(), key=lambda item: item.stat().st_mtime, reverse=True)
        if path.is_file() and not path.name.startswith(".")
    ]


_prefs = st.session_state.get("user_prefs") or {}
_lang = "en" if str(_prefs.get("language", "vi")).lower() == "en" else "vi"

render_page_header(
    "RECORDS / DATA MANAGEMENT",
    tr("Quản lý dữ liệu", "Data Management", _lang),
    tr(
        "Nhập dữ liệu lịch sử OHLCV, ánh xạ trường chuẩn và kiểm định chất lượng trước khi đưa vào staging dùng chung.",
        "Import OHLCV history, map canonical fields, and validate quality checks before staging.",
        _lang,
    ),
)

raw_files = list_local_files("data/raw")
processed_files = list_local_files("data/processed")
staged_count = 0
if STAGING_PATH.exists():
    try:
        staged_count = len(pd.read_csv(STAGING_PATH, low_memory=False))
    except Exception:
        staged_count = 0

render_kpi_grid([
    {
        "icon": "database",
        "label": tr("File gốc (data/raw)", "Raw files (data/raw)", _lang),
        "value": str(len(raw_files)),
        "caption": tr("Lưu nguyên byte không chỉnh sửa", "Stored byte-for-byte untouched", _lang),
    },
    {
        "icon": "shield",
        "label": tr("Bản dữ liệu xác nhận", "Validated files", _lang),
        "value": str(len(processed_files)),
        "delta": tr("Đã kiểm định", "Validated", _lang),
        "delta_tone": "pos",
        "caption": "data/processed/",
        "variant": "mint",
    },
    {
        "icon": "layers",
        "label": tr("Bản ghi staging", "Staged rows", _lang),
        "value": f"{staged_count:,}",
        "caption": tr("Hợp nhất vào phân tích & mô hình", "Merged into analytics & models", _lang),
    },
])

with st.container(border=True):
    render_section_heading(
        tr("Nhập dữ liệu mới", "Import New Dataset", _lang),
        tr("Hỗ trợ CSV và XLSX. File gốc luôn được giữ nguyên byte trong data/raw/.", "Supports CSV & XLSX. Raw files remain untouched in data/raw/.", _lang),
    )
    uploaded_file = st.file_uploader(
        tr("Chọn file lịch sử giao dịch", "Select OHLCV history file", _lang),
        type=["csv", "xlsx"],
        accept_multiple_files=False,
        help=tr("File có thể chứa một hoặc nhiều mã nếu có cột Ticker.", "File may include one or multiple tickers via the Ticker column.", _lang),
    )

    if uploaded_file is None:
        st.caption(tr("Chưa chọn file. Hệ thống không tự sinh dữ liệu mẫu.", "No file selected. Synthetic data is never generated automatically.", _lang))
    else:
        content = uploaded_file.getvalue()
        digest = file_digest(content)
        st.session_state.setdefault("saved_raw_uploads", {})
        st.session_state.setdefault("confirmed_uploads", {})

        upload_key = f"{digest}:{uploaded_file.name}"
        if upload_key not in st.session_state.saved_raw_uploads:
            try:
                saved_path = save_original_file(uploaded_file.name, content, PROJECT_ROOT)
                st.session_state.saved_raw_uploads[upload_key] = str(saved_path)
            except OSError as exc:
                st.error(
                    tr(f"Không thể lưu file gốc vào data/raw/: {exc}", f"Unable to save raw file into data/raw/: {exc}", _lang)
                )
                saved_path = None
        else:
            saved_path = Path(st.session_state.saved_raw_uploads[upload_key])

        file_columns = st.columns(3)
        file_columns[0].metric(tr("Tên file", "Filename", _lang), uploaded_file.name)
        file_columns[1].metric(tr("Định dạng", "Format", _lang), Path(uploaded_file.name).suffix.upper().lstrip("."))
        file_columns[2].metric(tr("Dung lượng", "Size", _lang), f"{len(content):,} bytes")
        if saved_path:
            st.caption(tr(f"Đã giữ nguyên file gốc tại: {saved_path.relative_to(PROJECT_ROOT)}", f"Preserved raw file at: {saved_path.relative_to(PROJECT_ROOT)}", _lang))

        try:
            raw_frame = read_stock_file(uploaded_file.name, content)
        except StockFileError as exc:
            st.error(str(exc))
            raw_frame = None

        if raw_frame is not None:
            suggestions = suggest_column_mapping(raw_frame.columns)
            sym_guess = suggestions.get("Ticker")
            preview_df = raw_frame.head(20)
            if sym_guess and sym_guess in raw_frame.columns:
                uniq_syms = raw_frame[sym_guess].dropna().astype(str).str.strip().str.upper()
                counts_s = uniq_syms.value_counts()
                if len(counts_s) > 1:
                    top_summary = ", ".join(f"{k} ({int(v):,})" for k, v in counts_s.head(8).items())
                    more_suffix = f" (+{len(counts_s) - 8} ...)" if len(counts_s) > 8 else ""
                    st.info(
                        tr(
                            f"Phát hiện **{len(counts_s)} mã cổ phiếu** trong cùng 1 file (cột `{sym_guess}`): {top_summary}{more_suffix}. "
                            "Bảng xem trước dưới đây trích mẫu đại diện từng mã.",
                            f"Detected **{len(counts_s)} tickers** in one file (column `{sym_guess}`): {top_summary}{more_suffix}. "
                            "Preview below samples rows from each ticker.",
                            _lang,
                        ),
                        icon=":material/layers:",
                    )
                    preview_df = raw_frame.groupby(sym_guess, sort=False).head(5).head(30)

            st.caption(
                tr(
                    f"Đã đọc {len(raw_frame):,} dòng · {len(raw_frame.columns)} cột. Xem trước dữ liệu:",
                    f"Read {len(raw_frame):,} rows · {len(raw_frame.columns)} columns. Data preview:",
                    _lang,
                )
            )
            st.dataframe(
                preview_df,
                hide_index=True,
                width="stretch",
                alt=tr("Bản xem trước của tệp lịch sử giao dịch vừa tải lên", "Preview of uploaded trading history file", _lang),
            )
            columns = [str(column) for column in raw_frame.columns]
            mapping: dict[str, str | None] = {}

            st.space("small")
            render_section_heading(
                tr("Ánh xạ trường dữ liệu", "Schema column mapping", _lang),
                tr(
                    "Các tên cột chỉ được tự nhận diện khi khớp alias đã biết; trường chưa rõ cần chọn thủ công.",
                    "Columns are auto-matched only on known aliases; map unrecognized columns manually.",
                    _lang,
                ),
            )
            field_labels = (
                {
                    "Date": "Ngày giao dịch",
                    "Open": "Giá mở cửa",
                    "High": "Giá cao nhất",
                    "Low": "Giá thấp nhất",
                    "Close": "Giá đóng cửa",
                    "Volume": "Khối lượng",
                    "Ticker": "Mã cổ phiếu",
                }
                if _lang == "vi"
                else {
                    "Date": "Trading Date",
                    "Open": "Open Price",
                    "High": "High Price",
                    "Low": "Low Price",
                    "Close": "Close Price",
                    "Volume": "Volume",
                    "Ticker": "Ticker",
                }
            )
            mapping_columns = st.columns(2, gap="large")
            for index, field in enumerate(CANONICAL_FIELDS):
                with mapping_columns[index % 2]:
                    choices = [NO_COLUMN, *columns]
                    if field == "Ticker":
                        choices = [NO_COLUMN, USE_TICKER_SELECTION, *columns]
                    suggestion = suggestions.get(field)
                    default_choice = suggestion if suggestion in choices else NO_COLUMN
                    selected = st.selectbox(
                        f"{field} — {field_labels[field]}",
                        choices,
                        index=choices.index(default_choice),
                        key=f"column_map_{digest}_{field}",
                    )
                    mapping[field] = None if selected in (NO_COLUMN, USE_TICKER_SELECTION) else selected

            ticker_override = None
            if mapping.get("Ticker") is None:
                ticker_placeholder = tr("— Chọn mã cổ phiếu —", "— Select ticker —", _lang)
                ticker_choice = st.selectbox(
                    tr("Chọn mã để gắn cho các dòng trong file", "Assign ticker to rows in file", _lang),
                    [ticker_placeholder, *PLANNED_TICKERS],
                    key=f"ticker_override_{digest}_{_lang}",
                )
                if ticker_choice != ticker_placeholder:
                    ticker_override = ticker_choice

            result = validate_stock_frame(raw_frame, mapping, ticker_override=ticker_override)
            st.space("small")
            render_section_heading(tr("Kết quả kiểm tra", "Validation results", _lang))

            date_range = (
                f"{result.date_min:%Y-%m-%d} → {result.date_max:%Y-%m-%d}"
                if result.date_min is not None and result.date_max is not None
                else tr("Chưa xác định", "Undefined", _lang)
            )
            summary_columns = st.columns(4)
            summary_columns[0].metric(tr("Tổng số dòng", "Total rows", _lang), f"{len(raw_frame):,}")
            summary_columns[1].metric(tr("Mã cổ phiếu", "Ticker", _lang), result.ticker or tr("Chưa xác định", "Undefined", _lang))
            summary_columns[2].metric(tr("Khoảng thời gian", "Date range", _lang), date_range)
            summary_columns[3].metric(
                tr("Trạng thái", "Status", _lang),
                tr("Đạt kiểm tra", "Passed", _lang) if result.is_valid else tr("Cần xử lý", "Action needed", _lang),
            )

            if result.errors:
                st.error(tr("Chưa thể xác nhận dữ liệu. Sửa file nguồn hoặc ánh xạ lại các cột:", "Cannot confirm dataset yet. Fix source file or re-map columns:", _lang))
                for issue in result.errors:
                    st.markdown(f"- {issue}")
            elif not saved_path:
                st.error(tr("Không thể xác nhận vì chưa lưu được file gốc.", "Cannot confirm because raw file was not saved.", _lang))
            else:
                st.success(tr("Các kiểm tra bắt buộc đã đạt. File gốc vẫn được giữ nguyên.", "Required checks passed. Original raw file remains intact.", _lang))
            for warning in result.warnings:
                st.warning(warning)

            if result.invalid_price_count and {"Open", "High", "Low", "Close", "Volume"}.issubset(result.data.columns):
                d_chk = result.data
                px_chk = d_chk[["Open", "High", "Low", "Close"]]
                bad_mask = (
                    (px_chk <= 0).any(axis=1)
                    | (d_chk["Volume"] < 0)
                    | (d_chk["Low"] > d_chk["High"])
                    | (d_chk["Low"] > d_chk["Open"])
                    | (d_chk["Low"] > d_chk["Close"])
                    | (d_chk["High"] < d_chk["Open"])
                    | (d_chk["High"] < d_chk["Close"])
                ).fillna(False)
                bad_rows = d_chk.loc[bad_mask]
                if not bad_rows.empty:
                    with st.expander(
                        tr(
                            f"Xem {len(bad_rows)} dòng vi phạm quy tắc giá OHLC trong file gốc",
                            f"Inspect {len(bad_rows)} OHLC anomaly rows in source file",
                            _lang,
                        )
                    ):
                        st.dataframe(
                            bad_rows.head(50),
                            hide_index=True,
                            width="stretch",
                            alt=tr("Các dòng vi phạm quy tắc OHLC dương hoặc High/Low", "Rows violating OHLC bounds", _lang),
                        )

            if "Ticker" in result.data.columns and result.data["Ticker"].dropna().nunique() > 1:
                per_sym = (
                    result.data.dropna(subset=["Ticker"])
                    .groupby("Ticker", as_index=False)
                    .agg(
                        Rows=("Ticker", "count"),
                        From=("Date", "min"),
                        To=("Date", "max"),
                    )
                )
                with st.expander(
                    tr(
                        f"Thống kê {len(per_sym)} mã cổ phiếu trong file đã ánh xạ",
                        f"Summary of {len(per_sym)} tickers in mapped file",
                        _lang,
                    ),
                    expanded=True,
                ):
                    st.dataframe(
                        per_sym,
                        hide_index=True,
                        width="stretch",
                        alt=tr("Bảng số dòng và khoảng thời gian theo từng mã cổ phiếu", "Row count and date range per ticker", _lang),
                    )

            if result.missing_counts:
                with st.expander(tr("Chi tiết giá trị thiếu và kiểu dữ liệu", "Missing values and data type details", _lang)):
                    st.dataframe(
                        pd.DataFrame(
                            {
                                tr("Trường", "Field", _lang): list(result.missing_counts),
                                tr("Giá trị thiếu", "Missing count", _lang): list(result.missing_counts.values()),
                                tr("Giá trị số không hợp lệ", "Invalid numeric count", _lang): [
                                    result.invalid_type_counts.get(field, 0)
                                    for field in result.missing_counts
                                ],
                            }
                        ),
                        hide_index=True,
                        width="stretch",
                        alt=tr("Thống kê giá trị thiếu và lỗi kiểu dữ liệu theo từng trường", "Missing values & type errors by field", _lang),
                    )

            st.caption(tr("Bản xem trước sau ánh xạ (không xóa dòng):", "Mapped preview (zero row drops):", _lang))
            st.dataframe(
                result.data.head(20),
                hide_index=True,
                width="stretch",
                alt=tr("Bản xem trước dữ liệu OHLCV sau khi ánh xạ trường chuẩn", "Mapped canonical OHLCV preview", _lang),
            )

            confirmation_key = f"{digest}:{result.ticker}:{tuple(mapping.items())}"
            confirmed = st.session_state.confirmed_uploads.get(confirmation_key)
            if confirmed:
                st.success(tr(f"Đã xác nhận bản dữ liệu: {Path(confirmed).relative_to(PROJECT_ROOT)}", f"Dataset confirmed: {Path(confirmed).relative_to(PROJECT_ROOT)}", _lang))
            elif result.is_valid and saved_path:
                if st.button(
                    tr("Xác nhận dữ liệu để sử dụng", "Confirm dataset for use", _lang),
                    icon=":material/check_circle:",
                    type="primary",
                    key=f"confirm_{digest}_{result.ticker}",
                    help=tr("Lưu bản CSV đã ánh xạ vào data/processed/. File gốc không bị sửa.", "Save mapped CSV copy to data/processed/. Raw file stays unchanged.", _lang),
                ):
                    try:
                        confirmed_path = save_confirmed_copy(
                            result.data,
                            uploaded_file.name,
                            result.ticker if result.ticker and ", " not in result.ticker else "MULTI",
                            PROJECT_ROOT,
                        )
                        st.session_state.confirmed_uploads[confirmation_key] = str(confirmed_path)
                        merged_rows = merge_staging(result.data)
                        clear_data_caches()
                        st.success(
                            f"Đã xác nhận và đưa dữ liệu vào staging dùng chung: "
                            f"{confirmed_path.relative_to(PROJECT_ROOT)} · "
                            f"{merged_rows:,} dòng staging sau hợp nhất."
                        )
                    except OSError as exc:
                        st.error(f"Không thể lưu bản dữ liệu đã xác nhận: {exc}")

st.space("small")

stored_column, confirmed_column = st.columns(2, gap="large")
with stored_column:
    with st.container(border=True):
        render_section_heading(tr("File gốc đã lưu", "Stored Raw Files", _lang), tr("Tệp gốc nguyên bản trong data/raw/.", "Untouched originals in data/raw/.", _lang))
        if raw_files:
            st.dataframe(
                pd.DataFrame(raw_files),
                hide_index=True,
                width="stretch",
                alt="Danh sách tệp dữ liệu gốc trong thư mục data/raw",
            )
        else:
            st.caption(tr("Chưa có file gốc. Tệp sẽ xuất hiện tại đây sau khi tải lên.", "No raw uploads yet.", _lang))

with confirmed_column:
    with st.container(border=True):
        render_section_heading(tr("Dữ liệu đã xác nhận", "Validated Datasets", _lang), tr("Các bản đã ánh xạ vượt qua kiểm tra bắt buộc.", "Mapped files passing schema checks.", _lang))
        if processed_files:
            st.dataframe(
                pd.DataFrame(processed_files),
                hide_index=True,
                width="stretch",
                alt="Danh sách tệp dữ liệu đã xác nhận trong thư mục data/processed",
            )
        else:
            st.caption(tr("Chưa có dữ liệu xác nhận. Dữ liệu lỗi hoặc chưa đủ trường sẽ không được thêm.", "No validated datasets yet.", _lang))

st.space("small")

with st.container(border=True):
    render_section_heading(
        tr("Khám phá dữ liệu hiện có (Processed + Staging)", "Explore Active Research Data (Processed + Staging)", _lang),
        tr("Chế độ xem chỉ đọc; bộ lọc bên dưới không làm thay đổi tệp nguồn.", "Read-only viewer; filters below never alter source files.", _lang),
    )
    processed_path = PROJECT_ROOT / "data" / "processed" / "stock_data_processed.csv"
    if processed_path.exists():
        try:
            browser = load_processed_cached()
            browser["Date"] = pd.to_datetime(browser["Date"], errors="coerce")
            ticker_options = sorted(browser["Ticker"].dropna().astype(str).unique())
            f1, f2 = st.columns([1.2, 1], vertical_alignment="bottom")
            show_all_tickers = f1.checkbox(
                tr(f"Hiển thị tất cả {len(ticker_options)} mã", f"Show all {len(ticker_options)} tickers", _lang),
                value=True,
                key="data_browser_all_tickers",
            )
            if show_all_tickers:
                selected_tickers = ticker_options
            else:
                selected_tickers = st.multiselect(
                    tr("Chọn mã cần xem", "Select tickers", _lang),
                    ticker_options,
                    default=ticker_options[:5],
                    key="data_browser_selected_tickers",
                )
            date_min = browser["Date"].min().date()
            date_max = browser["Date"].max().date()
            date_range = f2.date_input(
                tr("Lọc khoảng ngày", "Date filter", _lang),
                value=(date_min, date_max),
                min_value=date_min,
                max_value=date_max,
                key="data_browser_date_range",
            )
            filtered = browser.loc[browser["Ticker"].isin(selected_tickers)]
            if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
                start_date, end_date = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
                filtered = filtered.loc[filtered["Date"].between(start_date, end_date)]
            st.caption(
                tr(
                    f"{len(filtered):,} dòng phù hợp; hiển thị tối đa 1.000 dòng để giữ giao diện mượt mà.",
                    f"{len(filtered):,} matching rows; showing up to 1,000 rows for smooth rendering.",
                    _lang,
                )
            )
            st.dataframe(
                filtered.head(1000),
                hide_index=True,
                width="stretch",
                alt="Bảng dữ liệu lịch sử giao dịch đã lọc theo mã cổ phiếu và khoảng thời gian",
            )
        except (OSError, ValueError, KeyError) as exc:
            st.error(f"Error: {exc}")
    else:
        st.info("Missing stock_data_processed.csv")

st.space("small")

with st.container(border=True):
    render_section_heading(
        tr("Dữ liệu staging dùng chung", "Shared Staging Dataset", _lang),
        tr("Các dòng đã xác nhận ở trên được các trang phân tích và mô hình đọc chung với bộ Processed gốc.", "Validated additions merged with base Processed data for analytics & modeling.", _lang),
    )
    if STAGING_PATH.exists():
        try:
            staged_view = pd.read_csv(STAGING_PATH, low_memory=False)
            st.metric(tr("Số dòng staging", "Staged rows", _lang), f"{len(staged_view):,}")
            st.dataframe(
                staged_view.tail(100),
                hide_index=True,
                width="stretch",
                alt="100 bản ghi gần nhất trong tệp dữ liệu staging dùng chung",
            )
            if st.button(
                tr("Xóa dữ liệu staging", "Clear staging data", _lang),
                icon=":material/delete:",
                type="secondary",
                help=tr("Chỉ xóa phần dữ liệu bổ sung; không xóa stock_data_processed.csv hoặc file gốc.", "Removes staged additions only; base Processed and raw files stay intact.", _lang),
            ):
                clear_staging()
                clear_data_caches()
                st.success(tr("Đã xóa staging. Dữ liệu Processed gốc vẫn được giữ nguyên.", "Staging cleared. Base Processed data intact.", _lang))
                st.rerun()
        except Exception as exc:
            st.error(f"Error: {exc}")
    else:
        st.caption(tr("Chưa có dữ liệu staging. Xác nhận một file hợp lệ để đưa dữ liệu vào dùng chung.", "No staged rows yet.", _lang))
