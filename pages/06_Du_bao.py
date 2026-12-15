from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import RobustScaler, StandardScaler
import streamlit as st

from src.dashboard_ui import (
    render_empty_panel,
    render_kpi_grid,
    render_page_header,
    render_section_heading,
)
from src.data.cache import (
    build_market_board_snapshot_cached,
    load_processed_cached,
    predict_ticker_up_prob_cached,
    run_clustering_cached,
)
from src.data.research import PROCESSED_PATH, PROJECT_ROOT, STAGING_PATH
from src.echarts_charts import (
    render_echarts_bar,
    render_echarts_candlestick,
    render_echarts_cluster_scatter,
)
from src.features.market_board import (
    CAFEF_PRICE_MULTIPLIER,
    classify_vn_price_color,
    compute_ticker_technicals,
    hose_price_bounds_vnd,
)
from src.i18n import tr
from src.models.clustering import FEATURE_SETS, find_cluster_peers
from src.models.supervised import MODEL_DIR, predict_new_rows

_prefs = st.session_state.get("user_prefs") or {}
_lang = "en" if str(_prefs.get("language", "vi")).lower() == "en" else "vi"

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
    tr("Tra cứu mã & bảng giá HOSE", "Stock Lookup & HOSE Price Board", _lang),
    tr(
        "Tra cứu thông tin giao dịch chuẩn sàn Việt Nam (Tham chiếu, Trần/Sàn ±7%, GTGD, RSI-14, Nến Nhật) và hồ sơ cụm doanh nghiệp.",
        "Look up HOSE-standard quotes (Ref, Ceiling/Floor ±7%, Turnover, RSI-14, Candlestick) and corporate cluster profiles.",
        _lang,
    ),
)

try:
    raw = load_processed_cached()
    board_df = build_market_board_snapshot_cached()
except (FileNotFoundError, ValueError, OSError) as exc:
    render_empty_panel(tr("Chưa có dữ liệu cổ phiếu", "Stock data unavailable", _lang), str(exc))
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
        tr("Hồ sơ cổ phiếu (Nến & Chỉ báo)", "Stock Profile (Candles & Indicators)", _lang),
        tr("Bảng giá tổng hợp (43 mã HOSE)", "HOSE Market Board (43 Stocks)", _lang),
        tr("Hồ sơ phân cụm & PCA 2D", "Cluster Profiles & PCA 2D", _lang),
    ],
    on_change="rerun",
)

# ==============================================================================
# TAB 1: VIETSTOCK / FIREANT STYLE STOCK LOOKUP
# ==============================================================================
if tab_lookup.open:
    with tab_lookup:
        with st.container(border=True):
            c_sym, c_hor, c_ai = st.columns([1.15, 1.55, 0.95], vertical_alignment="bottom")
            selected_ticker = c_sym.selectbox(
                tr("Chọn mã cổ phiếu", "Select ticker", _lang),
                tickers,
                index=tickers.index("FPT") if "FPT" in tickers else 0,
                key="lookup_ticker",
            )
            horizon_opts = (
                ["3 tháng", "6 tháng", "1 năm", "Toàn bộ"]
                if _lang == "vi"
                else ["3 months", "6 months", "1 year", "All"]
            )
            horizon_label = (
                c_hor.segmented_control(
                    tr("Khung đồ thị", "Chart window", _lang),
                    horizon_opts,
                    default=horizon_opts[1],
                    selection_mode="single",
                    key=f"lookup_horizon_{_lang}",
                )
                or horizon_opts[1]
            )
            if c_ai.button(
                tr(f"Hỏi AI mã {selected_ticker}", f"Ask AI · {selected_ticker}", _lang),
                icon=":material/smart_toy:",
                width="stretch",
                key=f"lookup_ask_ai_{_lang}",
            ):
                _h_days_map = {
                    "3 tháng": 92, "3 months": 92,
                    "6 tháng": 183, "6 months": 183,
                    "1 năm": 365, "1 year": 365,
                    "Toàn bộ": None, "All": None,
                }
                st.session_state["ai_context_ticker"] = selected_ticker
                st.session_state["ai_context_horizon_days"] = _h_days_map.get(horizon_label, 183)
                st.session_state["ai_pending_prompt"] = (
                    f"Phân tích mã {selected_ticker} trong khung {horizon_label.lower()}."
                    if _lang == "vi"
                    else f"Analyze ticker {selected_ticker} over {horizon_label.lower()}."
                )
                st.session_state.hose_nav = "HOSE AI Assistant"
                st.rerun()

        ticker_raw = raw[raw["Ticker"].eq(selected_ticker)].sort_values("Date").copy()
        tech_all = compute_ticker_technicals(ticker_raw, price_multiplier=CAFEF_PRICE_MULTIPLIER)
        if tech_all.empty:
            render_empty_panel(
                tr("Không có dữ liệu hợp lệ", "No valid data", _lang),
                tr(f"Mã {selected_ticker} chưa có đủ dữ liệu giá.", f"Insufficient price data for {selected_ticker}.", _lang),
            )
            st.stop()

        days_map = {
            "3 tháng": 92, "3 months": 92,
            "6 tháng": 183, "6 months": 183,
            "1 năm": 365, "1 year": 365,
            "Toàn bộ": None, "All": None,
        }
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
            tr("Quá mua (>70)", "Overbought (>70)", _lang)
            if np.isfinite(rsi_val) and rsi_val >= 70
            else (tr("Quá bán (<30)", "Oversold (<30)", _lang) if np.isfinite(rsi_val) and rsi_val <= 30 else tr("Trung tính", "Neutral", _lang))
        )
        status_disp = status_label
        if _lang == "en":
            status_disp = {"Trần": "Ceiling", "Sàn": "Floor", "Tăng": "Up", "Giảm": "Down", "Tham chiếu": "Ref"}.get(status_label, status_label)
        gtgd_ty = float(last_row["GTGD_Ty_VND"]) if pd.notna(last_row["GTGD_Ty_VND"]) else 0.0
        vol_ratio = (
            float(last_row["Volume"]) / float(last_row["Volume_MA20"])
            if pd.notna(last_row["Volume_MA20"]) and float(last_row["Volume_MA20"]) > 0
            else np.nan
        )

        render_kpi_grid([
            {
                "icon": "trending",
                "label": tr(f"Giá đóng cửa · {selected_ticker}", f"Close Price · {selected_ticker}", _lang),
                "value": f"{close_vnd:,.0f} đ",
                "delta": f"{diff_vnd:+,.0f} đ ({chg_pct:+.2f}%)",
                "delta_tone": "pos" if diff_vnd > 0 else ("neg" if diff_vnd < 0 else "neu"),
                "caption": f"{status_disp} · {last_row['Date']:%d/%m/%Y}",
                "variant": "mint",
            },
            {
                "icon": "layers",
                "label": tr("Biên độ HOSE phiên kế (±7%)", "Next-session HOSE band (±7%)", _lang),
                "value": f"{close_vnd:,.0f} {'TC' if _lang == 'vi' else 'Ref'}",
                "delta": f"{'Trần' if _lang == 'vi' else 'Ceil'} {next_ceil_vnd:,.0f} · {'Sàn' if _lang == 'vi' else 'Floor'} {next_floor_vnd:,.0f}",
                "delta_tone": "neu",
                "caption": tr(f"Phiên vừa qua TC {ref_vnd:,.0f}", f"Prior Ref {ref_vnd:,.0f}", _lang),
            },
            {
                "icon": "database",
                "label": tr("Thanh khoản phiên cuối", "Latest Turnover", _lang),
                "value": f"{gtgd_ty:,.1f} {'tỷ' if _lang == 'vi' else 'Bn'}",
                "delta": f"{vol_ratio:.2f}x {'TB20' if _lang == 'vi' else 'Avg20'}" if np.isfinite(vol_ratio) else "—",
                "delta_tone": "pos" if np.isfinite(vol_ratio) and vol_ratio >= 1.2 else "neu",
                "caption": f"{'KL' if _lang == 'vi' else 'Vol'} {int(last_row['Volume']):,}",
            },
            {
                "icon": "activity",
                "label": tr("Động lượng RSI(14)", "RSI(14) Momentum", _lang),
                "value": f"{rsi_val:.1f}" if np.isfinite(rsi_val) else "—",
                "delta": rsi_state,
                "delta_tone": "neg" if np.isfinite(rsi_val) and rsi_val >= 70 else ("pos" if np.isfinite(rsi_val) and rsi_val <= 30 else "neu"),
                "caption": f"MA20 {ma20_vnd:,.0f} đ" if np.isfinite(ma20_vnd) else tr("Chưa đủ 20 phiên", "Need 20 sessions", _lang),
            },
        ])

        # Vietnamese stock-board strip: 52W High/Low + AI signal (cached in src.data.cache across page switches)
        tail_252 = tech_all.tail(252)
        high_52w = float(tail_252["High"].max()) * CAFEF_PRICE_MULTIPLIER
        low_52w = float(tail_252["Low"].min()) * CAFEF_PRICE_MULTIPLIER

        ai_note = tr("Chưa huấn luyện mô hình", "No trained model yet", _lang)
        clf_path = MODEL_DIR / "classification_best.joblib"
        if clf_path.exists():
            try:
                p_up = predict_ticker_up_prob_cached(
                    selected_ticker,
                    int(clf_path.stat().st_mtime),
                )
                if p_up is not None:
                    tone_txt = tr("Tích cực", "Bullish", _lang) if p_up >= 0.55 else tr("Thận trọng", "Cautious", _lang)
                    ai_note = tr(
                        f"Xác suất tăng phiên sau: {p_up:.1%} ({tone_txt})",
                        f"Next-session up probability: {p_up:.1%} ({tone_txt})",
                        _lang,
                    )
            except Exception:
                ai_note = tr("Chưa thể suy luận từ artifact hiện có", "Unable to score with saved artifact", _lang)

        st.html(f"""
        <div style="display:flex;flex-wrap:wrap;gap:10px;align-items:center;background:var(--sv-surface);border:1px solid var(--sv-border);color:var(--sv-ink);border-radius:14px;padding:0.75rem 1rem;margin-bottom:1rem;font-size:0.82rem;">
          <span><b>{tr('Biên độ 52T:', '52W Range:', _lang)}</b> <span style="color:#0891B2;font-weight:650;">{low_52w:,.0f} đ</span> – <span style="color:#9333EA;font-weight:650;">{high_52w:,.0f} đ</span></span>
          <span style="color:#D4D4DD;">|</span>
          <span><b>{tr('Trần/Sàn phiên cuối:', 'Last Ceil/Ref/Floor:', _lang)}</b> <span style="color:#9333EA;font-weight:650;">{ceil_vnd:,.0f}</span> / <span style="color:#CA8A04;font-weight:650;">{ref_vnd:,.0f}</span> / <span style="color:#0891B2;font-weight:650;">{floor_vnd:,.0f}</span></span>
          <span style="color:#D4D4DD;">|</span>
          <span><b>{tr('Tín hiệu AI:', 'AI Signal:', _lang)}</b> {ai_note}</span>
        </div>
        """)

        with st.container(border=True):
            render_section_heading(
                tr(
                    f"Biểu đồ kỹ thuật {selected_ticker} (Nến Nhật · MA20/50 · Bollinger · Volume · RSI-14)",
                    f"Technical Chart · {selected_ticker} (Candles · MA20/50 · Bollinger · Volume · RSI-14)",
                    _lang,
                ),
                tr(
                    f"Khung {horizon_label.lower()} · Giá quy đổi VND (x1.000 từ Close CafeF).",
                    f"Window: {horizon_label.lower()} · Native VND (x1,000 from CafeF Close).",
                    _lang,
                ),
            )
            render_echarts_candlestick(
                tech_view,
                x_labels=tech_view["Date"].dt.strftime("%d/%m/%Y").tolist(),
                price_scale=CAFEF_PRICE_MULTIPLIER,
                overlays=[
                    {"col": "MA20", "name": "MA20", "color": "#2563EB", "width": 1.6},
                    {"col": "MA50", "name": "MA50", "color": "#D97706", "width": 1.6},
                    {"col": "BB_Upper", "name": "BB Trên", "color": "#94A3B8", "width": 1.1, "dash": "dotted"},
                    {"col": "BB_Lower", "name": "BB Dưới", "color": "#94A3B8", "width": 1.1, "dash": "dotted"},
                ],
                lower_panel={
                    "title": "RSI(14)",
                    "y_min": 0,
                    "y_max": 100,
                    "lines": [
                        {
                            "col": "RSI_14",
                            "name": "RSI(14)",
                            "color": "#7C3AED",
                            "width": 1.8,
                            "mark_lines": [
                                {"yAxis": 70, "lineStyle": {"color": "#DC2626", "type": "dashed", "width": 1}},
                                {"yAxis": 30, "lineStyle": {"color": "#0F7B4D", "type": "dashed", "width": 1}},
                            ],
                        }
                    ],
                },
                price_title=tr("Giá (VND)", "Price (VND)", _lang),
                volume_title=tr("KLGD", "Volume", _lang),
                height=620,
                alt=tr(f"Biểu đồ nến Nhật, đường MA20, MA50, Bollinger Bands, khối lượng và RSI-14 của mã {selected_ticker}", f"Candlestick, MA20, MA50, Bollinger Bands, volume, and RSI-14 for {selected_ticker}", _lang),
                key=f"lookup_ta_candle_{selected_ticker}",
            )

        st.space("small")
        with st.container(border=True):
            render_section_heading(
                tr(f"Lịch sử giao dịch 20 phiên gần nhất · {selected_ticker}", f"Last 20 Trading Sessions · {selected_ticker}", _lang),
                tr("Hiển thị giá VND tham khảo, biến động phiên, khối lượng và giá trị giao dịch ước tính.", "Shows reference VND quotes, session change, volume, and estimated turnover.", _lang),
            )
            hist_20 = tech_view.tail(20).sort_values("Date", ascending=False).copy()
            c_dt = tr("Ngày", "Date", _lang)
            c_op = tr("Mở cửa", "Open", _lang)
            c_hi = tr("Cao nhất", "High", _lang)
            c_lo = tr("Thấp nhất", "Low", _lang)
            c_cl = tr("Đóng cửa", "Close", _lang)
            c_ch = tr("% Thay đổi", "% Change", _lang)
            c_vo = tr("KLGD", "Volume", _lang)
            c_va = tr("GTGD (Tỷ)", "Turnover (Bn)", _lang)
            hist_display = pd.DataFrame({
                c_dt: hist_20["Date"].dt.strftime("%d/%m/%Y"),
                c_op: (hist_20["Open"] * CAFEF_PRICE_MULTIPLIER).round(0),
                c_hi: (hist_20["High"] * CAFEF_PRICE_MULTIPLIER).round(0),
                c_lo: (hist_20["Low"] * CAFEF_PRICE_MULTIPLIER).round(0),
                c_cl: (hist_20["Close"] * CAFEF_PRICE_MULTIPLIER).round(0),
                c_ch: hist_20["Change_Pct"].round(2),
                c_vo: hist_20["Volume"].round(0),
                c_va: hist_20["GTGD_Ty_VND"].round(2),
                "RSI(14)": hist_20["RSI_14"].round(1),
            })
            st.dataframe(
                hist_display,
                hide_index=True,
                width="stretch",
                alt=tr(f"Bảng lịch sử 20 phiên gần nhất của cổ phiếu {selected_ticker}", f"Last 20 trading sessions for {selected_ticker}", _lang),
                column_config={
                    c_op: st.column_config.NumberColumn(format="%,.0f"),
                    c_hi: st.column_config.NumberColumn(format="%,.0f"),
                    c_lo: st.column_config.NumberColumn(format="%,.0f"),
                    c_cl: st.column_config.NumberColumn(format="%,.0f"),
                    c_ch: st.column_config.NumberColumn(format="%+.2f%%"),
                    c_vo: st.column_config.NumberColumn(format="%,.0f"),
                    c_va: st.column_config.NumberColumn(format="%,.2f"),
                    "RSI(14)": st.column_config.NumberColumn(format="%.1f"),
                },
            )

# ==============================================================================
# TAB 2: VIETNAMESE STOCK BOARD SNAPSHOT (SSI iBoard / VNDirect STYLE)
# ==============================================================================
if tab_board.open:
    with tab_board:
        if board_df.empty:
            render_empty_panel(tr("Chưa tạo được bảng giá", "Unable to build board", _lang), tr("Dữ liệu không đủ các cột OHLCV.", "Missing required OHLCV columns.", _lang))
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
                    default_labs["Cụm KMeans(3)"] = default_labs["Cluster"].map(lambda x: f"Cụm {int(x)}" if _lang == "vi" else f"Cluster {int(x)}")
                    board_view = board_view.merge(default_labs[["Mã CP", "Cụm KMeans(3)"]], on="Mã CP", how="left")

            n_up = int(board_view["Trạng thái"].isin(["Tăng", "Trần"]).sum())
            n_flat = int(board_view["Trạng thái"].eq("Tham chiếu").sum())
            n_down = int(board_view["Trạng thái"].isin(["Giảm", "Sàn"]).sum())
            total_gtgd = float(board_view["GTGD (Tỷ)"].sum())

            render_kpi_grid([
                {"icon": "trending", "label": tr("Số mã Tăng / Trần", "Advancers / Ceiling", _lang), "value": str(n_up), "delta_tone": "pos", "caption": tr("Sắc xanh / tím", "Green / Purple", _lang), "variant": "mint"},
                {"icon": "layers", "label": tr("Đứng giá (Tham chiếu)", "Unchanged (Ref)", _lang), "value": str(n_flat), "caption": tr("Sắc vàng", "Yellow", _lang)},
                {"icon": "activity", "label": tr("Số mã Giảm / Sàn", "Decliners / Floor", _lang), "value": str(n_down), "delta_tone": "neg", "caption": tr("Sắc đỏ / xanh lơ", "Red / Cyan", _lang)},
                {"icon": "wallet", "label": tr("Tổng GTGD ước tính", "Estimated Turnover", _lang), "value": f"{total_gtgd:,.1f} {'tỷ' if _lang == 'vi' else 'Bn'}", "caption": tr("Phiên dữ liệu cuối", "Latest session", _lang)},
            ])

            with st.container(border=True):
                f_left, f_right = st.columns([2, 1], vertical_alignment="bottom")
                filt_opts = (
                    ["Tất cả", "Tăng / Trần", "Giảm / Sàn", "RSI > 70 (Quá mua)", "RSI < 30 (Quá bán)"]
                    if _lang == "vi"
                    else ["All", "Up / Ceiling", "Down / Floor", "RSI > 70 (Overbought)", "RSI < 30 (Oversold)"]
                )
                status_filter = (
                    f_left.segmented_control(
                        tr("Lọc nhanh bảng giá", "Quick board filter", _lang),
                        filt_opts,
                        default=filt_opts[0],
                        selection_mode="single",
                        key=f"board_status_filter_{_lang}",
                    )
                    or filt_opts[0]
                )
                search_code = f_right.text_input(
                    tr("Tìm theo mã", "Filter ticker", _lang),
                    placeholder="FPT, HPG...",
                    key="board_ticker_search",
                ).strip().upper()

                filtered = board_view.copy()
                if status_filter == filt_opts[1]:
                    filtered = filtered[filtered["Trạng thái"].isin(["Tăng", "Trần"])]
                elif status_filter == filt_opts[2]:
                    filtered = filtered[filtered["Trạng thái"].isin(["Giảm", "Sàn"])]
                elif status_filter.startswith("RSI > 70"):
                    filtered = filtered[filtered["RSI(14)"].fillna(-1) >= 70]
                elif status_filter.startswith("RSI < 30"):
                    filtered = filtered[filtered["RSI(14)"].fillna(999) <= 30]
                if search_code:
                    filtered = filtered[filtered["Mã CP"].str.contains(search_code, na=False)]

                st.caption(tr(f"Hiển thị {len(filtered)}/{len(board_view)} mã cổ phiếu ở phiên gần nhất.", f"Showing {len(filtered)}/{len(board_view)} stocks on latest session.", _lang))
                st.dataframe(
                    filtered,
                    hide_index=True,
                    width="stretch",
                    alt=tr("Bảng giá điện tử tổng hợp 43 cổ phiếu HOSE với giá tham chiếu, trần, sàn, khối lượng và RSI-14", "HOSE 43-stock electronic price board", _lang),
                    column_config={
                        "Mã CP": st.column_config.TextColumn(label=tr("Mã CP", "Ticker", _lang), pinned=True),
                        "Tham chiếu": st.column_config.NumberColumn(label=tr("Tham chiếu", "Ref", _lang), format="%,.0f"),
                        "Trần (+7%)": st.column_config.NumberColumn(label=tr("Trần (+7%)", "Ceil (+7%)", _lang), format="%,.0f"),
                        "Sàn (-7%)": st.column_config.NumberColumn(label=tr("Sàn (-7%)", "Floor (-7%)", _lang), format="%,.0f"),
                        "Mở cửa": st.column_config.NumberColumn(label=tr("Mở cửa", "Open", _lang), format="%,.0f"),
                        "Cao nhất": st.column_config.NumberColumn(label=tr("Cao nhất", "High", _lang), format="%,.0f"),
                        "Thấp nhất": st.column_config.NumberColumn(label=tr("Thấp nhất", "Low", _lang), format="%,.0f"),
                        "Đóng cửa": st.column_config.NumberColumn(label=tr("Đóng cửa", "Close", _lang), format="%,.0f"),
                        "+/- (VND)": st.column_config.NumberColumn(label="+/- (VND)", format="%+,.0f"),
                        "% Thay đổi": st.column_config.NumberColumn(label="%", format="%+.2f%%"),
                        "KLGD": st.column_config.NumberColumn(label=tr("KLGD", "Volume", _lang), format="%,.0f"),
                        "GTGD (Tỷ)": st.column_config.NumberColumn(label=tr("GTGD (Tỷ)", "Turnover (Bn)", _lang), format="%,.2f"),
                        "KL / TB20": st.column_config.NumberColumn(label=tr("KL / TB20", "Vol / Avg20", _lang), format="%.2fx"),
                        "RSI(14)": st.column_config.NumberColumn(format="%.1f"),
                        "MA20 (VND)": st.column_config.NumberColumn(format="%,.0f"),
                        "Đỉnh 52T": st.column_config.NumberColumn(label=tr("Đỉnh 52T", "52W High", _lang), format="%,.0f"),
                        "Đáy 52T": st.column_config.NumberColumn(label=tr("Đáy 52T", "52W Low", _lang), format="%,.0f"),
                        "Trạng thái": st.column_config.TextColumn(label=tr("Trạng thái", "Status", _lang)),
                    },
                )
                st.download_button(
                    tr("Tải bảng giá CSV", "Download price board CSV", _lang),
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
                tr("Chưa có kết quả phân cụm", "No clustering results yet", _lang),
                tr("Hãy nạp dữ liệu Processed và chạy thí nghiệm tại trang Phân cụm.", "Load processed data and run clustering on the Clustering page.", _lang),
            )
        else:
            if live_diagnostics.get("insufficient_history_tickers"):
                st.warning(
                    tr(
                        "Các mã chưa đủ 21 phiên nên tạm chưa xuất hiện trên bản đồ cụm: ",
                        "Tickers with fewer than 21 sessions are omitted from cluster map: ",
                        _lang,
                    )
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
                choice = st.selectbox(tr("Cấu hình phân cụm", "Clustering configuration", _lang), configs["label"].tolist(), key="profile_cluster_cfg")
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
                    "label": tr("Doanh nghiệp phân loại", "Classified stocks", _lang),
                    "value": str(len(labs)),
                    "caption": f"{tr('Thuật toán', 'Algorithm', _lang)} {cfg.Algorithm}",
                },
                {
                    "icon": "sparkles",
                    "label": tr("Số cụm (không tính noise)", "Clusters (excl. noise)", _lang),
                    "value": str(n_clusters),
                    "delta": str(cfg.Scaler),
                    "delta_tone": "pos",
                    "caption": str(cfg.Feature_Set),
                    "variant": "mint",
                },
                {
                    "icon": "activity",
                    "label": "DBSCAN Noise",
                    "value": str(n_noise),
                    "caption": tr("Mã tách biệt ngoài cụm chính", "Outliers outside main clusters", _lang),
                },
            ])

            left, right = st.columns([1, 1.25], gap="large")
            with left:
                with st.container(border=True):
                    render_section_heading(
                        tr("Quy mô từng cụm", "Cluster Sizes", _lang),
                        tr("Số lượng doanh nghiệp thuộc mỗi nhãn kỹ thuật.", "Number of stocks per technical cluster label.", _lang),
                    )
                    col_c = tr("Cụm", "Cluster", _lang)
                    col_n = tr("Số mã", "Count", _lang)
                    counts = (
                        labs.assign(**{col_c: labs["Cluster"].map(lambda x: "Noise (-1)" if x == -1 else f"{col_c} {x}")})
                        .groupby(col_c)
                        .size()
                        .reset_index(name=col_n)
                    )
                    render_echarts_bar(
                        counts,
                        category_col=col_c,
                        value_col=col_n,
                        colors=["#F15A29", "#18181B", "#10B981", "#6366F1", "#F59E0B"],
                        height=320,
                        value_name=col_n,
                        value_formatter="%,d",
                        alt=tr("Biểu đồ cột số lượng doanh nghiệp trong từng cụm kỹ thuật", "Bar chart of ticker counts per cluster", _lang),
                        key="lookup_cluster_sizes",
                    )

            with right:
                with st.container(border=True):
                    render_section_heading(
                        tr("Hồ sơ đặc trưng theo cụm", "Cluster Feature Profiles", _lang),
                        tr("Giá trị tổng hợp trung vị trên từng cụm.", "Median feature summary by cluster.", _lang),
                    )
                    st.dataframe(
                        prof.drop(columns=["Tickers"], errors="ignore"),
                        hide_index=True,
                        width="stretch",
                        alt=tr("Bảng hồ sơ đặc trưng trung vị của từng cụm doanh nghiệp", "Median feature summary table per cluster", _lang),
                    )

            st.space("small")

            with st.container(border=True):
                pca_hdr_left, pca_hdr_right = st.columns([2.2, 1], vertical_alignment="center")
                with pca_hdr_left:
                    render_section_heading(
                        tr("Bản đồ phân cụm PCA 2D", "PCA 2D Cluster Map", _lang),
                        tr(
                            "PCA giảm chiều để trực quan hóa; vòng tròn nét đứt là phạm vi quan sát của cụm.",
                            "PCA reduces dimensions for visualization; dashed rings show cluster bounds.",
                            _lang,
                        ),
                    )
                with pca_hdr_right:
                    show_pca_labels = st.toggle(
                        tr("Hiển thị nhãn mã trên bản đồ", "Show ticker labels on map", _lang),
                        value=True,
                        key="pca_show_labels",
                    )

                feature_cols = FEATURE_SETS[cfg.Feature_Set]
                scaler = StandardScaler() if cfg.Scaler == "StandardScaler" else RobustScaler()
                X = scaler.fit_transform(features[feature_cols])
                coords = PCA(n_components=2, random_state=42).fit_transform(X)
                plot = labs.merge(features[["Ticker"]], on="Ticker", how="left").reset_index(drop=True)
                plot["PC1"] = np.round(coords[:, 0], 3)
                plot["PC2"] = np.round(coords[:, 1], 3)
                plot["Cụm"] = plot["Cluster"].map(lambda x: "Noise (-1)" if x == -1 else f"{'Cụm' if _lang == 'vi' else 'Cluster'} {x}")

                render_echarts_cluster_scatter(
                    plot,
                    x_col="PC1",
                    y_col="PC2",
                    label_col="Ticker",
                    group_id_col="Cluster",
                    group_name_col="Cụm",
                    x_title=tr("Thành phần chính PC1", "Principal Component PC1", _lang),
                    y_title=tr("Thành phần chính PC2", "Principal Component PC2", _lang),
                    tooltip_template="<b>{@Ticker}</b> ({a})<br/>PC1: <b>{@PC1}</b><br/>PC2: <b>{@PC2}</b>",
                    show_labels=show_pca_labels,
                    palette=["#F15A29", "#10B981", "#4F46E5", "#D97706", "#EC4899", "#0891B2"],
                    height=560,
                    alt=tr("Bản đồ phân cụm doanh nghiệp trong không gian PCA 2D", "2D PCA stock cluster map", _lang),
                    key="lookup_pca_scatter",
                )

            st.space("small")

            with st.container(border=True):
                render_section_heading(
                    tr("Tra cứu chi tiết doanh nghiệp", "Detailed Stock Profile Lookup", _lang),
                    tr("Xem nhãn kỹ thuật, đặc trưng chi tiết và các mã cùng cụm.", "Inspect technical cluster label, detailed features, and peers.", _lang),
                )
                ticker_cls = st.selectbox(tr("Chọn mã cổ phiếu", "Select ticker", _lang), sorted(features["Ticker"].astype(str).unique()), key="profile_ticker")
                row = features.loc[features["Ticker"].astype(str).eq(ticker_cls)].iloc[0]
                lab = labs.loc[labs["Ticker"].astype(str).eq(ticker_cls), "Cluster"]
                c1, c2 = st.columns([1, 2.2], gap="large")
                with c1:
                    cluster_label = (
                        f"{'Cụm' if _lang == 'vi' else 'Cluster'} {int(lab.iloc[0])}"
                        if len(lab) and int(lab.iloc[0]) != -1
                        else ("Noise (-1)" if len(lab) else tr("Chưa có", "N/A", _lang))
                    )
                    st.metric(tr("Nhãn cụm kỹ thuật", "Technical Cluster Label", _lang), cluster_label)
                    members = (
                        labs.loc[labs["Cluster"].eq(int(lab.iloc[0])), "Ticker"].astype(str).tolist()
                        if len(lab)
                        else []
                    )
                    if members:
                        chips = "".join(f'<span class="ticker">{m}</span>' for m in members)
                        st.caption(tr("Doanh nghiệp cùng cụm:", "Same-cluster peers:", _lang))
                        st.html(f'<div style="margin-top:4px;">{chips}</div>')
                    st.space("small")
                    st.download_button(
                        tr("Tải hồ sơ doanh nghiệp CSV", "Download profile CSV", _lang),
                        features.to_csv(index=False).encode("utf-8-sig"),
                        "company_features.csv",
                        "text/csv",
                        icon=":material/download:",
                        width="stretch",
                    )
                with c2:
                    st.dataframe(
                        pd.DataFrame({
                            tr("Đặc trưng", "Feature", _lang): row.index.astype(str),
                            tr("Giá trị", "Value", _lang): [
                                f"{val:,.6g}" if isinstance(val, (int, float, np.number)) else str(val)
                                for val in row.values
                            ],
                        }),
                        hide_index=True,
                        width="stretch",
                        alt=tr(f"Bảng chi tiết các chỉ số đặc trưng của doanh nghiệp {ticker_cls}", f"Detailed feature values for {ticker_cls}", _lang),
                    )
                    peers_df = find_cluster_peers(
                        features,
                        labels,
                        ticker_cls,
                        feature_set=str(cfg.Feature_Set),
                        algorithm=str(cfg.Algorithm),
                        scaler=str(cfg.Scaler),
                        params=str(cfg.Parameters),
                        top_n=5,
                    )
                    if not peers_df.empty:
                        st.caption(
                            tr(
                                f"Top 5 cổ phiếu gần nhất về đặc trưng biến động với {ticker_cls} (khoảng cách Euclid chuẩn hóa):",
                                f"Top 5 nearest peers in volatility/return features to {ticker_cls} (scaled Euclidean distance):",
                                _lang,
                            )
                        )
                        st.dataframe(
                            peers_df,
                            hide_index=True,
                            width="stretch",
                            alt=tr(f"Top 5 doanh nghiệp tương đồng đặc trưng rủi ro với {ticker_cls}", f"Top 5 nearest risk-feature peers for {ticker_cls}", _lang),
                        )
