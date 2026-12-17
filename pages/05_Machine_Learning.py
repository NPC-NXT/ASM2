from __future__ import annotations

import pandas as pd
import streamlit as st

from src.dashboard_ui import (
    render_kpi_grid,
    render_page_header,
    render_section_heading,
)
from src.data.cache import build_conditional_features_cached, clear_data_caches, load_processed_cached
from src.data.research import PROJECT_ROOT
from src.echarts_charts import render_echarts_bar, render_echarts_cluster_scatter
from src.features.market_board import CAFEF_PRICE_MULTIPLIER
from src.i18n import t
from src.models.clustering import (
    lookup_item_in_clusters,
    rank_clustering_configs,
    run_clustering,
    run_interactive_clustering,
    save_run,
)

ARTIFACT_DIR = PROJECT_ROOT / "artifacts" / "clustering"
ANALYSIS_DIR = PROJECT_ROOT / "data" / "analysis"
REPORT_DIR = PROJECT_ROOT / "reports"

prefs = st.session_state.get("user_prefs") or {}
lang = "en" if str(prefs.get("language", "vi")).lower() == "en" else "vi"

render_page_header(
    "INTELLIGENCE / STOCK CLUSTERING",
    t("cls.title", lang),
    t("cls.sub", lang),
)

try:
    raw = load_processed_cached()
except Exception as exc:
    st.error(f"{'Không thể nạp dữ liệu HOSE' if lang == 'vi' else 'Unable to load HOSE data'}: {exc}")
    st.stop()

raw["Date"] = pd.to_datetime(raw["Date"], errors="coerce")
raw["Ticker"] = raw["Ticker"].astype("string").str.strip().str.upper()
raw = raw.dropna(subset=["Date", "Ticker", "Close", "Volume"]).sort_values(["Ticker", "Date"])
all_tickers = sorted(raw["Ticker"].astype(str).unique())
min_date = raw["Date"].min().date()
max_date = raw["Date"].max().date()

# ==============================================================================
# A. KHU VỰC LỰA CHỌN DỮ LIỆU ĐƠN GIẢN, DỄ HIỂU
# ==============================================================================
with st.container(border=True):
    render_section_heading(
        "Thiết lập phân cụm" if lang == "vi" else "Clustering setup",
        "Chọn phạm vi cổ phiếu, khoảng thời gian và thuật toán rồi bấm Bắt đầu phân cụm."
        if lang == "vi"
        else "Select scope, date range, and algorithm, then run clustering.",
    )
    mode_options = [t("cls.mode_market", lang), t("cls.mode_multi", lang), t("cls.mode_single", lang)]
    selected_mode_label = (
        st.segmented_control(
            t("cls.mode_label", lang),
            mode_options,
            default=mode_options[0],
            selection_mode="single",
            key=f"cls_mode_ctrl_{lang}",
        )
        or mode_options[0]
    )
    if selected_mode_label == mode_options[2]:
        mode_code = "single"
    elif selected_mode_label == mode_options[1]:
        mode_code = "multi"
    else:
        mode_code = "market"

    c1, c2, c3, c4 = st.columns([1.45, 1.1, 0.95, 0.75], vertical_alignment="bottom")
    single_sym = None
    multi_syms = all_tickers
    if mode_code == "single":
        single_sym = c1.selectbox(
            "Chọn 1 mã cổ phiếu" if lang == "vi" else "Select ticker",
            all_tickers,
            index=all_tickers.index("FPT") if "FPT" in all_tickers else 0,
            key="cls_single_ticker",
        )
    elif mode_code == "multi":
        multi_syms = c1.multiselect(
            "Chọn các mã phân tích" if lang == "vi" else "Select tickers",
            all_tickers,
            default=all_tickers[:12],
            key="cls_multi_tickers",
        )
    else:
        c1.text_input(
            "Phạm vi cổ phiếu" if lang == "vi" else "Stock universe",
            value=f"{len(all_tickers)} mã HOSE" if lang == "vi" else f"{len(all_tickers)} HOSE stocks",
            disabled=True,
            key=f"cls_all_market_disp_{lang}",
        )

    period_opts = (
        ["6 tháng", "1 năm", "2 năm", "Toàn bộ", "Tùy chọn"]
        if lang == "vi"
        else ["6 months", "1 year", "2 years", "All data", "Custom"]
    )
    period_choice = c2.selectbox(
        "Khoảng thời gian" if lang == "vi" else "Time period",
        period_opts,
        index=1,
        key=f"cls_period_select_{lang}",
    )
    algo_choice = c3.selectbox(
        "Thuật toán" if lang == "vi" else "Algorithm",
        ["KMeans", "Agglomerative", "DBSCAN"],
        index=0,
        key="cls_algo_select",
    )
    if algo_choice == "DBSCAN":
        k_val = 4
        c4.number_input("Số cụm K" if lang == "vi" else "Clusters (K)", min_value=2, max_value=8, value=4, disabled=True, key="cls_k_disabled")
    else:
        k_val = int(
            c4.number_input(
                "Số cụm K" if lang == "vi" else "Clusters (K)",
                min_value=2,
                max_value=8,
                value=4,
                step=1,
                key="cls_k_input",
            )
        )

    if period_choice in {"Tùy chọn", "Custom"}:
        d1, d2 = st.columns(2)
        d_start = d1.date_input("Từ ngày" if lang == "vi" else "From date", value=max(min_date, (pd.Timestamp(max_date) - pd.Timedelta(days=365)).date()), min_value=min_date, max_value=max_date, key="cls_date_start")
        d_end = d2.date_input("Đến ngày" if lang == "vi" else "To date", value=max_date, min_value=min_date, max_value=max_date, key="cls_date_end")
    else:
        days_map = {
            "6 tháng": 183, "6 months": 183,
            "1 năm": 365, "1 year": 365,
            "2 năm": 730, "2 years": 730,
        }
        d_days = days_map.get(period_choice)
        d_end = max_date
        d_start = min_date if d_days is None else max(min_date, (pd.Timestamp(max_date) - pd.Timedelta(days=d_days)).date())

    with st.expander(t("cls.advanced", lang), expanded=False, icon=":material/tune:"):
        adv1, adv2, adv3, adv4 = st.columns(4)
        scaler_name = adv1.selectbox("Chuẩn hóa dữ liệu" if lang == "vi" else "Feature scaler", ["StandardScaler", "RobustScaler"], index=0, key="cls_scaler")
        include_liq = adv2.checkbox("Dùng đặc trưng thanh khoản (GTGD)" if lang == "vi" else "Include turnover feature (GTGD)", value=True, key="cls_include_liq")
        db_eps = float(adv3.number_input("DBSCAN eps", min_value=0.3, max_value=3.0, value=1.25, step=0.05, key="cls_db_eps"))
        db_min = int(adv4.number_input("DBSCAN min_samples", min_value=2, max_value=8, value=3, step=1, key="cls_db_min"))

    run_clicked = st.button(
        t("cls.run_btn", lang),
        icon=":material/play_arrow:",
        type="primary",
        width="stretch",
        key="cls_run_btn",
    )

existing_res = st.session_state.get("interactive_clustering_result")
needs_lang_sync = bool(existing_res and existing_res.get("metadata", {}).get("language") != lang)
if run_clicked or "interactive_clustering_result" not in st.session_state or needs_lang_sync:
    try:
        res = run_interactive_clustering(
            raw,
            mode=mode_code,
            tickers=multi_syms,
            single_ticker=single_sym,
            date_start=d_start,
            date_end=d_end,
            algorithm=algo_choice,
            n_clusters=k_val,
            scaler_name=scaler_name,
            include_liquidity=include_liq,
            dbscan_eps=db_eps,
            dbscan_min_samples=db_min,
            price_multiplier=CAFEF_PRICE_MULTIPLIER,
            language=lang,
        )
        res["metadata"]["language"] = lang
        st.session_state["interactive_clustering_result"] = res
        st.session_state["interactive_clustering_error"] = ""
    except Exception as exc:
        st.session_state["interactive_clustering_error"] = str(exc)

if st.session_state.get("interactive_clustering_error"):
    st.error(st.session_state["interactive_clustering_error"])
    st.stop()

result = st.session_state["interactive_clustering_result"]
pts_df = result["points"]
meta = result["metadata"]
cards = result["cluster_cards"]
narrative = result["narrative"]

# ==============================================================================
# B. KHU VỰC TỔNG QUAN KẾT QUẢ (5 KPI THẺ GỌN)
# ==============================================================================
k_cards = [
    {
        "icon": "layers",
        "label": ("Tổng số mẫu phân tích" if meta["mode"] == "single" else "Tổng số mã phân tích") if lang == "vi" else "Items analyzed",
        "value": str(meta["n_items"]),
        "caption": f"{meta['period_start']} → {meta['period_end']}",
    },
    {
        "icon": "sparkles",
        "label": "Số cụm tạo thành" if lang == "vi" else "Clusters formed",
        "value": str(meta["n_clusters_formed"]),
        "delta": meta["algorithm"],
        "delta_tone": "pos",
        "caption": f"Silhouette {meta['silhouette_score']}" if meta.get("silhouette_score") is not None else ("Chỉ số nội bộ" if lang == "vi" else "Internal score"),
        "variant": "mint",
    },
    {
        "icon": "trending",
        "label": "Cụm lớn nhất" if lang == "vi" else "Largest cluster",
        "value": str(meta["largest_cluster_size"]),
        "caption": "Số mẫu nhiều nhất" if lang == "vi" else "Max cluster size",
    },
    {
        "icon": "activity",
        "label": "Cụm nhỏ nhất" if lang == "vi" else "Smallest cluster",
        "value": str(meta["smallest_cluster_size"]),
        "caption": "Số mẫu ít nhất" if lang == "vi" else "Min cluster size",
    },
    {
        "icon": "database",
        "label": "Số đặc trưng" if lang == "vi" else "Features used",
        "value": str(meta["n_features"]),
        "caption": meta["scaler"],
    },
]
render_kpi_grid(k_cards)

# ==============================================================================
# C. BIỂU ĐỒ PHÂN CỤM CHÍNH + TÌM KIẾM & LÀM NỔI BẬT MÃ
# ==============================================================================
with st.container(border=True):
    ch_left, ch_mid, ch_right = st.columns([1.4, 1.3, 1.1], vertical_alignment="bottom")
    with ch_left:
        render_section_heading(
            "Biểu đồ phân cụm cổ phiếu" if lang == "vi" else "Cluster Visualization",
            "Mỗi điểm là một mã (hoặc pha biến động); bấm vào chú giải để ẩn/hiện cụm, cuộn chuột để thu phóng."
            if lang == "vi"
            else "Each point represents a stock (or regime); click legend entries to toggle clusters, scroll to zoom.",
        )
    chart_modes = (
        ["Biểu đồ PCA 2D", "Lợi suất & Độ biến động", "Phân bố số lượng theo cụm"]
        if lang == "vi"
        else ["PCA 2D Scatter", "Return vs Volatility", "Cluster Distribution"]
    )
    chart_mode = (
        ch_mid.segmented_control(
            "Dạng biểu đồ" if lang == "vi" else "Chart view",
            chart_modes,
            default=chart_modes[0],
            selection_mode="single",
            key=f"cls_chart_mode_{lang}",
        )
        or chart_modes[0]
    )
    no_hi = "— Không làm nổi bật —" if lang == "vi" else "— None —"
    item_choices = [no_hi] + sorted(pts_df["Item"].astype(str).tolist())
    highlight_choice = ch_right.selectbox(
        "Tìm & làm nổi bật mã" if lang == "vi" else "Find & highlight ticker",
        item_choices,
        key=f"cls_highlight_item_{lang}",
    )
    highlight_item = None if highlight_choice == no_hi else highlight_choice

    cluster_palette = ["#F15A29", "#10B981", "#4F46E5", "#D97706", "#EC4899", "#0891B2", "#64748B", "#14151A"]
    if chart_mode == chart_modes[2]:
        col_grp = "Nhóm" if lang == "vi" else "Cluster"
        col_cnt = "Số lượng" if lang == "vi" else "Count"
        counts_df = result["clusters"][["cluster_label", "count"]].rename(columns={"cluster_label": col_grp, "count": col_cnt})
        render_echarts_bar(
            counts_df,
            category_col=col_grp,
            value_col=col_cnt,
            colors=cluster_palette,
            height=420,
            x_title=col_grp,
            y_title=col_cnt,
            alt="Biểu đồ phân bố số lượng mã cổ phiếu trong từng cụm" if lang == "vi" else "Stock count distribution per cluster",
            key=f"cls_bar_chart_{lang}",
        )
    else:
        is_ret_vol = chart_mode == chart_modes[1]
        x_col = "Annualized_Volatility_Pct" if is_ret_vol else "PC1"
        y_col = "Annualized_Return_Pct" if is_ret_vol else "PC2"

        plot_df = pts_df.copy()
        yr_unit = "%/năm" if lang == "vi" else "%/yr"
        liq_unit = "tỷ VND" if lang == "vi" else "Bn VND"
        plot_df["Ret_Fmt"] = plot_df["Annualized_Return_Pct"].map(lambda v: f"{float(v):+.2f}{yr_unit}")
        plot_df["Vol_Fmt"] = plot_df["Annualized_Volatility_Pct"].map(lambda v: f"{float(v):.2f}{yr_unit}")
        plot_df["Liq_Fmt"] = plot_df["Avg_Liquidity_Ty"].map(lambda v: f"{float(v):,.2f} {liq_unit}")
        plot_df["Mdd_Fmt"] = plot_df["Max_Drawdown_Pct"].map(lambda v: f"{float(v):.2f}%")

        tooltip_tpl = (
            "<b>{@Item}</b> ({a})<br/>"
            "Lợi suất TB: <b>{@Ret_Fmt}</b><br/>"
            "Biến động TB: <b>{@Vol_Fmt}</b><br/>"
            "Thanh khoản TB: <b>{@Liq_Fmt}</b><br/>"
            "Sụt giảm tối đa: <b>{@Mdd_Fmt}</b>"
            if lang == "vi"
            else "<b>{@Item}</b> ({a})<br/>"
            "Avg Return: <b>{@Ret_Fmt}</b><br/>"
            "Volatility: <b>{@Vol_Fmt}</b><br/>"
            "Avg Liquidity: <b>{@Liq_Fmt}</b><br/>"
            "Max Drawdown: <b>{@Mdd_Fmt}</b>"
        )

        ev = meta.get("pca_explained_variance", [0, 0])
        if is_ret_vol:
            x_lbl = "Độ biến động quy năm (%/năm)" if lang == "vi" else "Annualized Volatility (%/yr)"
            y_lbl = "Lợi suất trung bình quy năm (%/năm)" if lang == "vi" else "Annualized Return (%/yr)"
        else:
            x_lbl = (
                f"Thành phần chính PC1 ({ev[0] if len(ev) > 0 else 0:.1f}% · trục chiếu toán học PCA)"
                if lang == "vi"
                else f"Principal Component PC1 ({ev[0] if len(ev) > 0 else 0:.1f}% · PCA projection axis)"
            )
            y_lbl = (
                f"Thành phần chính PC2 ({ev[1] if len(ev) > 1 else 0:.1f}% · trục chiếu toán học PCA)"
                if lang == "vi"
                else f"Principal Component PC2 ({ev[1] if len(ev) > 1 else 0:.1f}% · PCA projection axis)"
            )

        render_echarts_cluster_scatter(
            plot_df,
            x_col=x_col,
            y_col=y_col,
            x_title=x_lbl,
            y_title=y_lbl,
            tooltip_template=tooltip_tpl,
            extra_cols=("Ret_Fmt", "Vol_Fmt", "Liq_Fmt", "Mdd_Fmt"),
            highlight_item=highlight_item,
            highlight_label="Đang chọn" if lang == "vi" else "Selected",
            palette=cluster_palette,
            height=500,
            alt="Biểu đồ scatter 2D tương tác thể hiện các nhóm cổ phiếu theo màu cụm và vị trí tương đồng" if lang == "vi" else "Interactive 2D cluster scatter visualization",
            key=f"cls_scatter_{'rv' if is_ret_vol else 'pca'}_{lang}",
        )
        if not is_ret_vol:
            st.caption(
                "Lưu ý: PC1 và PC2 là hai trục nén chiều của thuật toán PCA để đưa nhiều chỉ số lên mặt phẳng 2D — không phải giá cổ phiếu hay lợi suất trực tiếp."
                if lang == "vi"
                else "Note: PC1 and PC2 are mathematical PCA projection axes compressing multiple features onto 2D — not stock price or direct return."
            )

# ==============================================================================
# F. TRA CỨU MỘT MÃ TRONG KẾT QUẢ PHÂN CỤM
# ==============================================================================
st.space("small")
with st.container(border=True):
    render_section_heading(
        t("cls.lookup_title", lang),
        "Chọn mã cổ phiếu để xem thuộc cụm nào, các mã tương đồng và so sánh với trung bình cụm."
        if lang == "vi"
        else "Select a stock to view its cluster assignment, peers, and comparison against cluster averages.",
    )
    item_list_sorted = sorted(pts_df["Item"].astype(str).tolist())
    lookup_target = st.selectbox(
        "Chọn mã cần tra cứu" if lang == "vi" else "Lookup item",
        item_list_sorted,
        index=item_list_sorted.index(highlight_item) if highlight_item in item_list_sorted else 0,
        key="cls_lookup_box",
    )
    lu = lookup_item_in_clusters(result, lookup_target)
    if lu is not None:
        l1, l2 = st.columns([1.1, 1.5], gap="large")
        with l1:
            st.metric("Cụm được phân nhóm" if lang == "vi" else "Assigned cluster", lu["cluster_name"])
            st.caption(f"{'Các mã cùng nhóm' if lang == 'vi' else 'Same-cluster peers'} ({len(lu['peers'])}):")
            st.write(", ".join(lu["peers"]) if lu["peers"] else ("Không có mã khác trong cụm này." if lang == "vi" else "No other peers."))
        with l2:
            st.dataframe(
                lu["comparison"],
                hide_index=True,
                width="stretch",
                alt=f"So sánh đặc trưng của {lookup_target} với giá trị trung bình của cụm" if lang == "vi" else f"Feature comparison of {lookup_target} vs cluster mean",
            )

# ==============================================================================
# D. BẢNG THÀNH PHẦN TỪNG CỤM & E. GIẢI THÍCH KẾT QUẢ TỰ ĐỘNG
# ==============================================================================
st.space("small")
with st.container(border=True):
    render_section_heading(
        "Thành phần từng cụm cổ phiếu" if lang == "vi" else "Cluster Components",
        "Nhận xét mô tả được tính hoàn toàn từ số liệu quá khứ trong giai đoạn đã chọn, không phải dự báo tương lai."
        if lang == "vi"
        else "Descriptive summary calculated strictly from historical data in the chosen period, not a forecast.",
    )
    cols_per_row = 2
    for i in range(0, len(cards), cols_per_row):
        row_cols = st.columns(cols_per_row, gap="large")
        for j, card in enumerate(cards[i:i + cols_per_row]):
            with row_cols[j]:
                with st.container(border=True):
                    unit_lbl = "mẫu" if lang == "vi" else "items"
                    st.markdown(f"#### {card['cluster_label']} ({card['count']} {unit_lbl})")
                    st.caption(card["descriptor"])
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Lợi suất TB/năm" if lang == "vi" else "Avg Return/yr", f"{card['avg_return_pct']:+.1f}%")
                    m2.metric("Biến động TB" if lang == "vi" else "Avg Volatility", f"{card['avg_volatility_pct']:.1f}%")
                    m3.metric(
                        "Thanh khoản TB" if lang == "vi" else "Avg Liquidity",
                        f"{card['avg_liquidity_ty']:,.1f} {'tỷ' if lang == 'vi' else 'Bn'}",
                    )
                    st.markdown(f"**{'Danh sách mã' if lang == 'vi' else 'Tickers'}:** {card['tickers_str']}")

st.space("small")
with st.container(border=True):
    render_section_heading(
        t("cls.explain_title", lang),
        "Tổng hợp tự động bằng ngôn ngữ tự nhiên từ kết quả phân cụm hiện tại."
        if lang == "vi"
        else "Automated natural-language summary generated directly from the computed clustering metrics.",
    )
    st.markdown(narrative["overview"])
    e1, e2 = st.columns(2, gap="large")
    with e1:
        st.markdown(f"**{'Điểm nổi bật' if lang == 'vi' else 'Key Highlights'}**")
        st.markdown(narrative["highlights"])
        st.markdown(f"**{'Những điều cần lưu ý' if lang == 'vi' else 'Important Caveats'}**")
        st.markdown(narrative["cautions"])
    with e2:
        st.markdown(f"**{'So sánh giữa các cụm' if lang == 'vi' else 'Cluster Comparison'}**")
        st.markdown(narrative["comparison"])
        st.markdown(f"**{'Cách đọc biểu đồ' if lang == 'vi' else 'How to Read the Chart'}**")
        st.markdown(narrative["chart_guide"])

# ==============================================================================
# G. XUẤT BÁO CÁO (CSV · PDF · PNG · MARKDOWN)
# ==============================================================================
st.space("small")
with st.container(border=True):
    render_section_heading(
        t("cls.export_title", lang),
        "Báo cáo bao gồm khoảng thời gian, danh sách mã, thuật toán, số cụm K, biểu đồ và giải thích."
        if lang == "vi"
        else "Reports include date range, ticker list, algorithm, K clusters, chart, and explanation.",
    )
    ex1, ex2, ex3, ex4 = st.columns(4)
    ex1.download_button(
        "Xuất kết quả CSV" if lang == "vi" else "Export CSV results",
        lambda: pts_df.to_csv(index=False).encode("utf-8-sig"),
        file_name="hose_clustering_results.csv",
        mime="text/csv",
        icon=":material/table_view:",
        width="stretch",
        key="cls_dl_csv",
    )
    def _lazy_pdf() -> bytes:
        from src.reporting.experiment_report import build_clustering_pdf_bytes

        return build_clustering_pdf_bytes(result, language=lang)

    def _lazy_png() -> bytes:
        from src.reporting.experiment_report import build_clustering_chart_png_bytes

        return build_clustering_chart_png_bytes(
            result,
            chart_kind=_png_kind,
            highlight_item=highlight_item,
        )

    def _lazy_md() -> bytes:
        from src.reporting.experiment_report import build_clustering_markdown_report

        return build_clustering_markdown_report(result, language=lang).encode("utf-8")

    ex2.download_button(
        "Xuất báo cáo PDF" if lang == "vi" else "Export PDF report",
        _lazy_pdf,
        file_name="hose_clustering_report.pdf",
        mime="application/pdf",
        icon=":material/picture_as_pdf:",
        width="stretch",
        key="cls_dl_pdf",
    )
    _png_kind = "ret_vol" if chart_mode == chart_modes[1] else "pca"
    ex3.download_button(
        "Tải hình biểu đồ PNG" if lang == "vi" else "Download PNG chart",
        _lazy_png,
        file_name="hose_clustering_chart.png",
        mime="image/png",
        icon=":material/image:",
        width="stretch",
        key="cls_dl_png",
    )
    ex4.download_button(
        "Xuất giải thích (.md)" if lang == "vi" else "Export explanation (.md)",
        _lazy_md,
        file_name="hose_clustering_explanation.md",
        mime="text/markdown",
        icon=":material/description:",
        width="stretch",
        key="cls_dl_md",
    )

# ==============================================================================
# LƯU & ĐỐI CHIẾU THÍ NGHIỆM TÁI LẬP ĐA CẤU HÌNH (MỞ RỘNG)
# ==============================================================================
st.space("small")
bench_exp = st.expander(
    "Thí nghiệm tái lập đa cấu hình & Consensus Score (Kỹ thuật nâng cao)"
    if lang == "vi"
    else "Multi-config Reproducibility Benchmark & Consensus Score (Advanced)",
    on_change="rerun",
    icon=":material/science:",
)
if bench_exp.open:
    with bench_exp:
        try:
            features, sensitivity, diagnostics = build_conditional_features_cached()
            if st.button(
                "Chạy bộ thí nghiệm đa cấu hình & lưu artifacts" if lang == "vi" else "Run multi-config benchmark & save artifacts",
                icon=":material/play_arrow:",
                key="run_clustering_btn",
            ):
                run = run_clustering(features, random_state=42)
                run.metadata["quality_diagnostics"] = diagnostics
                save_run(run, features, ARTIFACT_DIR)
                ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
                sensitivity.to_csv(ANALYSIS_DIR / "features_sensitivity.csv", index=False, encoding="utf-8-sig")
                from src.reporting.experiment_report import write_experiment_report

                write_experiment_report(features, run, diagnostics, REPORT_DIR, sensitivity=sensitivity)
                clear_data_caches()
                st.success(
                    "Đã lưu artifacts đa cấu hình vào artifacts/clustering và reports/."
                    if lang == "vi"
                    else "Saved multi-config artifacts to artifacts/clustering and reports/."
                )
            if (ARTIFACT_DIR / "clustering_metrics.csv").exists():
                metrics_df = pd.read_csv(ARTIFACT_DIR / "clustering_metrics.csv")
                stab_path = ARTIFACT_DIR / "kmeans_stability.csv"
                stab_df = pd.read_csv(stab_path) if stab_path.exists() else None
                ranked = rank_clustering_configs(metrics_df, stability=stab_df)
                st.dataframe(
                    ranked.head(12),
                    hide_index=True,
                    width="stretch",
                    alt="Bảng xếp hạng đa tiêu chí các cấu hình phân cụm" if lang == "vi" else "Multi-criteria clustering configuration ranking",
                )
        except Exception as exc:
            st.error(f"{'Không thể chạy bộ thí nghiệm đa cấu hình' if lang == 'vi' else 'Benchmark failed'}: {exc}")
