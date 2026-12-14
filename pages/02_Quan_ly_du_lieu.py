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
from src.data.research import (
    STAGING_PATH,
    analyze_ticker_batch,
    clear_staging,
    get_active_universe_tickers,
    list_upload_events,
    merge_staging,
    record_upload_event,
)
from src.i18n import tr
from src.preferences import format_timestamp_display
from src.data.stock_data import (
    CANONICAL_FIELDS,
    PLANNED_TICKERS,
    StockFileError,
    file_digest,
    filter_valid_ohlcv_rows,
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
active_universe = get_active_universe_tickers()
_cur_user = st.session_state.get("auth_user") or {}
_uploader_name = str(_cur_user.get("username") or _cur_user.get("full_name") or "local_user")
_tz_name = str(_prefs.get("timezone", "Asia/Ho_Chi_Minh"))
_date_fmt = str(_prefs.get("date_format", "DD/MM/YYYY"))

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
        "label": tr("Tổng số mã đang dùng", "Active ticker universe", _lang),
        "value": str(len(active_universe)),
        "delta": tr(f"+{staged_count:,} dòng staging", f"+{staged_count:,} staged rows", _lang),
        "delta_tone": "pos" if staged_count > 0 else "neu",
        "caption": tr("Đồng bộ cho toàn bộ trang & mô hình", "Synced across analytics, ML & simulator", _lang),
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

            clean_df, excluded_rows = filter_valid_ohlcv_rows(result.data)
            if result.errors:
                if not clean_df.empty:
                    st.warning(
                        tr(
                            f"Phát hiện vấn đề ở một số ít dòng, nhưng vẫn còn **{len(clean_df):,} dòng sạch** có thể hợp nhất ngay bên dưới (file gốc trong `data/raw/` vẫn giữ nguyên):",
                            f"A few rows failed strict checks, but **{len(clean_df):,} valid rows** are ready to merge right below (raw file remains untouched):",
                            _lang,
                        )
                    )
                else:
                    st.error(tr("Chưa thể xác nhận dữ liệu. Sửa file nguồn hoặc ánh xạ lại các cột:", "Cannot confirm dataset yet. Fix source file or re-map columns:", _lang))
                for issue in result.errors:
                    st.markdown(f"- {issue}")
            elif not saved_path:
                st.error(tr("Không thể xác nhận vì chưa lưu được file gốc.", "Cannot confirm because raw file was not saved.", _lang))
            else:
                st.success(tr("Các kiểm tra bắt buộc đã đạt. File gốc vẫn được giữ nguyên.", "Required checks passed. Original raw file remains intact.", _lang))
            for warning in result.warnings:
                st.warning(warning)

            # Action panel placed directly below validation summary so users can confirm/merge immediately without scrolling past large previews
            confirmation_key = f"{digest}:{result.ticker}:{tuple(mapping.items())}"
            confirmed = st.session_state.confirmed_uploads.get(confirmation_key)
            if confirmed:
                st.success(tr(f"Đã xác nhận bản dữ liệu: {Path(confirmed).relative_to(PROJECT_ROOT)}", f"Dataset confirmed: {Path(confirmed).relative_to(PROJECT_ROOT)}", _lang))
            elif saved_path:
                can_commit = False
                data_to_merge = result.data
                if result.is_valid:
                    can_commit = True
                elif not clean_df.empty:
                    allow_clean_merge = st.checkbox(
                        tr(
                            f"Bỏ qua {excluded_rows:,} dòng vi phạm OHLC/thiếu/trùng để hợp nhất ngay {len(clean_df):,} dòng sạch vào hệ thống (file gốc trong data/raw/ vẫn giữ nguyên)",
                            f"Exclude {excluded_rows:,} flagged/duplicate rows and merge {len(clean_df):,} clean rows now (raw file stays untouched)",
                            _lang,
                        ),
                        value=True,
                        key=f"allow_clean_{digest}_{result.ticker}",
                    )
                    if allow_clean_merge:
                        can_commit = True
                        data_to_merge = clean_df

                if can_commit:
                    if st.button(
                        tr(
                            f"Xác nhận & Hợp nhất {len(data_to_merge):,} dòng vào hệ thống",
                            f"Confirm & Merge {len(data_to_merge):,} rows into universe",
                            _lang,
                        ),
                        icon=":material/check_circle:",
                        type="primary",
                        key=f"confirm_{digest}_{result.ticker}",
                        help=tr("Lưu bản CSV đã kiểm định và hợp nhất vào staging dùng chung cho toàn bộ trang.", "Save validated CSV and merge into shared staging for all workspace modules.", _lang),
                    ):
                        try:
                            clean_tickers = sorted(
                                data_to_merge["Ticker"].dropna().astype(str).str.strip().str.upper().unique().tolist()
                            )
                            confirmed_path = save_confirmed_copy(
                                data_to_merge,
                                uploaded_file.name,
                                clean_tickers[0] if len(clean_tickers) == 1 else "MULTI",
                                PROJECT_ROOT,
                            )
                            st.session_state.confirmed_uploads[confirmation_key] = str(confirmed_path)
                            merged_rows = merge_staging(data_to_merge)
                            clear_data_caches()
                            updated_universe = get_active_universe_tickers()
                            batch_stats = analyze_ticker_batch(data_to_merge)
                            record_upload_event(
                                filename=uploaded_file.name,
                                raw_path=str(saved_path.relative_to(PROJECT_ROOT)),
                                tickers=clean_tickers,
                                rows_ingested=len(data_to_merge),
                                rows_excluded=0 if result.is_valid else excluded_rows,
                                total_universe_after=len(updated_universe),
                                date_min=f"{pd.to_datetime(data_to_merge['Date']).min():%Y-%m-%d}",
                                date_max=f"{pd.to_datetime(data_to_merge['Date']).max():%Y-%m-%d}",
                                uploaded_by=_uploader_name,
                                ticker_summary=batch_stats.to_dict("records"),
                            )
                            st.success(
                                tr(
                                    f"Đã tiếp nhận & hợp nhất {len(data_to_merge):,} dòng ({', '.join(clean_tickers)})! "
                                    f"Tập thể dữ liệu hiện có **{len(updated_universe)} mã**, đã đồng bộ sang Tổng quan, Tra cứu mã, Analytics, Phân cụm, Dự báo & Simulator.",
                                    f"Merged {len(data_to_merge):,} rows ({', '.join(clean_tickers)})! "
                                    f"Shared universe now holds **{len(updated_universe)} tickers** across Overview, Lookup, Analytics, Clustering, Forecast & Simulator.",
                                    _lang,
                                )
                            )
                            if not batch_stats.empty:
                                st.dataframe(
                                    batch_stats,
                                    hide_index=True,
                                    width="stretch",
                                    alt=tr("Phân tích nhanh từng mã vừa hợp nhất vào hệ thống", "Quick per-ticker analysis for merged batch", _lang),
                                )
                        except OSError as exc:
                            st.error(f"Không thể lưu bản dữ liệu đã xác nhận: {exc}")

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
            preview_mapped = result.data.head(20)
            if "Ticker" in result.data.columns and result.data["Ticker"].dropna().nunique() > 1:
                preview_mapped = result.data.groupby("Ticker", sort=False).head(5).head(30)
            st.dataframe(
                preview_mapped,
                hide_index=True,
                width="stretch",
                alt=tr("Bản xem trước dữ liệu OHLCV sau khi ánh xạ trường chuẩn", "Mapped canonical OHLCV preview", _lang),
            )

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
                rem_u = get_active_universe_tickers()
                record_upload_event(
                    filename="staging_reset",
                    raw_path="",
                    tickers=[],
                    rows_ingested=0,
                    rows_excluded=0,
                    total_universe_after=len(rem_u),
                    date_min="",
                    date_max="",
                    uploaded_by=_uploader_name,
                    action="CLEAR_STAGING",
                )
                st.success(tr("Đã xóa staging. Dữ liệu Processed gốc vẫn được giữ nguyên.", "Staging cleared. Base Processed data intact.", _lang))
                st.rerun()
        except Exception as exc:
            st.error(f"Error: {exc}")
    else:
        st.caption(tr("Chưa có dữ liệu staging. Xác nhận một file hợp lệ để đưa dữ liệu vào dùng chung.", "No staged rows yet.", _lang))

st.space("small")

with st.container(border=True):
    render_section_heading(
        tr("Nhật ký tiếp nhận & Phân tích các lần đẩy dữ liệu", "Dataset Ingestion Audit & Batch Analysis", _lang),
        tr("Lưu lại thời gian đẩy, tài khoản, các mã đã hợp nhất và tổng số mã toàn hệ thống.", "Tracks upload timestamp, user, ingested tickers, and total active universe count.", _lang),
    )
    events_df = list_upload_events(limit=50)
    if events_df.empty:
        st.caption(tr("Chưa có lịch sử hợp nhất dữ liệu nào được ghi nhận.", "No dataset merge history recorded yet.", _lang))
    else:
        disp_ev = events_df.copy()
        disp_ev["Thời gian" if _lang == "vi" else "Time"] = disp_ev["timestamp_utc"].map(
            lambda ts: format_timestamp_display(ts, tz_name=_tz_name, date_format=_date_fmt)
        )
        cols_ev = [c for c in [
            "Thời gian" if _lang == "vi" else "Time",
            "action", "uploaded_by", "filename", "tickers",
            "rows_ingested", "rows_excluded", "total_universe_after", "date_min", "date_max",
        ] if c in disp_ev.columns]
        st.dataframe(
            disp_ev[cols_ev],
            hide_index=True,
            width="stretch",
            alt=tr("Nhật ký thời gian đẩy file và phân tích từng đợt hợp nhất dữ liệu", "Timestamped dataset ingestion history", _lang),
        )
        if STAGING_PATH.exists():
            try:
                staged_raw = pd.read_csv(STAGING_PATH, low_memory=False)
                staged_analysis = analyze_ticker_batch(staged_raw)
                if not staged_analysis.empty:
                    st.caption(tr("Phân tích các mã đang có trong phần dữ liệu bổ sung (Staging):", "Per-ticker analytics for active staged additions:", _lang))
                    st.dataframe(
                        staged_analysis,
                        hide_index=True,
                        width="stretch",
                        alt=tr("Thống kê phân tích cho các mã cổ phiếu vừa đẩy thêm vào hệ thống", "Per-ticker stats for staged stocks", _lang),
                    )
            except Exception:
                pass
