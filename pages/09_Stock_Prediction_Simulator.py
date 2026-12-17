from __future__ import annotations

from datetime import datetime, timedelta, timezone
import time
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from src.currency import convert_amount, format_display_money, get_active_fx_rate
from src.dashboard_ui import (
    render_kpi_grid,
    render_page_header,
    render_section_heading,
)
from src.data.universe import RESEARCH_TICKERS
from src.echarts_charts import render_echarts_candlestick
from src.i18n import t, tr
from src.market_data import (
    DEFAULT_MARKET_CACHE_DB,
    MarketClientError,
    MarketDataCache,
    MarketDataProvider,
    RESTMarketDataClient,
    StreamingMarketDataClient,
    compute_prediction_expiry,
    get_hose_session_state,
)
from src.preferences import format_timestamp_display
from src.simulator import (
    DEFAULT_SIMULATOR_DB,
    DEFAULT_VIRTUAL_CAPITAL_USD,
    PaperAccountService,
    PredictionRules,
    PredictionService,
    SettlementService,
    SimulatorError,
    SimulatorStore,
    TradingHistoryRepository,
    UserAccountService,
)


def _safe_secrets():
    try:
        return st.secrets
    except Exception:
        return None


@st.cache_resource
def _get_simulator_store() -> SimulatorStore:
    return SimulatorStore(DEFAULT_SIMULATOR_DB)


@st.cache_resource
def _get_market_cache() -> MarketDataCache:
    return MarketDataCache(DEFAULT_MARKET_CACHE_DB)


def _build_provider(provider_code: str = "vn_live") -> MarketDataProvider:
    sec = _safe_secrets()
    code = str(provider_code or "vn_live").strip().lower()
    if code in ("ssi", "vietstock"):
        rest = RESTMarketDataClient.from_environment(code, secrets_mapping=sec)
        if not rest.is_configured:
            rest = RESTMarketDataClient.for_public_vn("vn_live")
    else:
        rest = RESTMarketDataClient.for_public_vn(code)
    ws_url = ""
    token = ""
    if rest.is_configured and rest.config is not None:
        token = rest.config.api_key
    stream = StreamingMarketDataClient(ws_url=ws_url)
    if token and ws_url:
        stream.connect(token_or_key=token)
    return MarketDataProvider(
        rest_client=rest,
        stream_client=stream,
        cache=_get_market_cache(),
    )


def _format_bar_labels(dates: pd.Series, *, tz_name: str = "Asia/Ho_Chi_Minh") -> list[str]:
    """Build compact unique category labels (MM-DD or HH:MM) in local Vietnam timezone."""
    from zoneinfo import ZoneInfo

    parsed = pd.to_datetime(dates, errors="coerce", utc=True)
    try:
        tz = ZoneInfo(tz_name)
    except Exception:
        tz = ZoneInfo("Asia/Ho_Chi_Minh")
    labels: list[str] = []
    seen: dict[str, int] = {}
    for ts in parsed:
        if pd.isna(ts):
            base = "N/A"
        else:
            local_ts = ts.tz_convert(tz)
            if local_ts.hour == 0 and local_ts.minute == 0 and local_ts.second == 0:
                base = local_ts.strftime("%m-%d")
            elif local_ts.second == 0:
                base = local_ts.strftime("%d/%m %H:%M")
            else:
                base = local_ts.strftime("%H:%M:%S")
        cnt = seen.get(base, 0) + 1
        seen[base] = cnt
        labels.append(base if cnt == 1 else f"{base} #{cnt}")
    return labels


def _render_settled_outcome_banner(settled_rows: list[dict[str, Any]], *, lang: str, disp_cur: str, fx: Any) -> None:
    """Highlight WIN/LOSS/DRAW settlements clearly right above the chart."""
    for item in settled_rows:
        st_code = str(item.get("status", ""))
        sym = str(item.get("ticker", ""))
        direction = str(item.get("direction", ""))
        entry_px = float(item.get("entry_price") or 0.0)
        settle_px = item.get("settlement_price")
        pnl_usd = item.get("net_pnl_usd")
        pnl_str = (
            format_display_money(float(pnl_usd), base_currency="USD", display_currency=disp_cur, fx=fx, signed=True)
            if pnl_usd is not None
            else "—"
        )
        px_str = f"{float(settle_px):,.0f} đ" if settle_px is not None else "—"
        if st_code == "WIN":
            st.success(
                tr(
                    f"THẮNG #{item['prediction_id']} · {sym} ({direction}): Vào {entry_px:,.0f} đ → Chốt {px_str} · Lời {pnl_str}",
                    f"WIN #{item['prediction_id']} · {sym} ({direction}): Entry {entry_px:,.0f} đ → Close {px_str} · Profit {pnl_str}",
                    lang,
                ),
                icon=":material/emoji_events:",
            )
        elif st_code == "LOSS":
            st.error(
                tr(
                    f"THUA #{item['prediction_id']} · {sym} ({direction}): Vào {entry_px:,.0f} đ → Chốt {px_str} · Lỗ {pnl_str}",
                    f"LOSS #{item['prediction_id']} · {sym} ({direction}): Entry {entry_px:,.0f} đ → Close {px_str} · Loss {pnl_str}",
                    lang,
                ),
                icon=":material/trending_down:",
            )
        elif st_code == "DRAW":
            st.info(
                tr(
                    f"HÒA #{item['prediction_id']} · {sym} ({direction}): Hoàn lại 100% vốn ({entry_px:,.0f} đ → {px_str})",
                    f"DRAW #{item['prediction_id']} · {sym} ({direction}): 100% stake refunded ({entry_px:,.0f} đ → {px_str})",
                    lang,
                ),
                icon=":material/balance:",
            )
        elif st_code == "WAITING_DATA":
            st.warning(
                tr(
                    f"CHỜ DỮ LIỆU #{item['prediction_id']} · {sym}: Thiếu giá kết thúc hợp lệ, chưa tự quyết toán.",
                    f"WAITING DATA #{item['prediction_id']} · {sym}: Missing valid settlement quote; held safely.",
                    lang,
                ),
                icon=":material/hourglass_empty:",
            )


prefs = st.session_state.get("user_prefs") or {}
lang = "en" if str(prefs.get("language", "vi")).lower() == "en" else "vi"
disp_cur = "USD" if str(prefs.get("currency", "USD")).upper() == "USD" else "VND"
tz_name = str(prefs.get("timezone", "Asia/Ho_Chi_Minh"))
date_fmt = str(prefs.get("date_format", "DD/MM/YYYY"))
fx = get_active_fx_rate(secrets_mapping=_safe_secrets())

render_page_header(
    "EXECUTION / STOCK PREDICTION SIMULATOR",
    t("sim.title", lang),
    t("sim.sub", lang),
)

store = _get_simulator_store()
user_svc = UserAccountService(store)
acct_svc = PaperAccountService(store)
rules = PredictionRules(reward_rate=0.85, draw_threshold_pct=0.0, min_stake_usd=10.0, max_stake_usd=5_000.0)
pred_svc = PredictionService(store, rules=rules)
settle_svc = SettlementService(store)
history_repo = TradingHistoryRepository(store)

st.session_state.setdefault("sim_api_provider_code", "vn_live")
st.session_state.setdefault("sim_real_auto_refresh", True)
st.session_state.setdefault("sim_real_resolution", "1")
provider = _build_provider(st.session_state["sim_api_provider_code"])

# Strict per-user account binding (no cross-user access)
current_profile = user_svc.resolve_auth_user(st.session_state.get("auth_user"))
uid = str(current_profile["user_id"])

# Auto-settle any expired orders on page rerun for the active user
initial_settled = settle_svc.settle_due_predictions(provider, user_id=uid, now=datetime.now(timezone.utc))
if initial_settled:
    st.session_state["sim_last_settled"] = initial_settled
account = acct_svc.get_account(uid, min_stake_usd=rules.min_stake_usd)

st.session_state.setdefault("sim_active_tab_id", "market")
st.session_state.setdefault("sim_selected_ticker", "FPT" if "FPT" in RESEARCH_TICKERS else RESEARCH_TICKERS[0])
st.session_state.setdefault("sim_market_mode_code", "REAL_MARKET_DATA")
st.session_state.setdefault("sim_auto_stream", True)
st.session_state.setdefault("sim_last_settled", [])

# Top Market Mode & HOSE Schedule Strip
session_state = get_hose_session_state()
mode_labels = {
    "REAL MARKET DATA": "REAL_MARKET_DATA",
    "SIMULATED MARKET": "SIMULATED_MARKET",
}
inv_mode_labels = {v: k for k, v in mode_labels.items()}
cur_mode_label = inv_mode_labels.get(st.session_state["sim_market_mode_code"], "REAL MARKET DATA")

provider_options = {
    "vn_live": "Auto Live · Vietcap (VCI) + DNSE + SSI",
    "vietcap": "Vietcap Securities (VCI PriceBoard)",
    "ssi_iboard": "SSI Securities (iBoard Live)",
    "dnse": "DNSE Securities (EntradeX Chart)",
}

with st.container(border=True):
    m1, m2, m3 = st.columns([1.35, 1.4, 1.25], vertical_alignment="bottom")
    chosen_mode_label = (
        m1.segmented_control(
            tr("Chế độ nguồn dữ liệu thị trường", "Market data source mode", lang),
            list(mode_labels.keys()),
            default=cur_mode_label,
            selection_mode="single",
            key=f"sim_market_mode_ctrl_{cur_mode_label}",
        )
        or cur_mode_label
    )
    market_mode = mode_labels[chosen_mode_label]
    st.session_state["sim_market_mode_code"] = market_mode

    with m2:
        session_lbl = session_state.code if lang == "en" else session_state.label_vi
        st.caption(f"{tr('Lịch sàn HOSE (UTC+7)', 'HOSE Schedule (UTC+7)', lang)}: **{session_lbl}**")
        if market_mode == "SIMULATED_MARKET":
            api_desc = tr(
                "Động cơ nến giả lập trực tiếp: tự nhảy giá mỗi 2 giây để thực hành 24/7.",
                "Live Simulated Candle Engine: streams price ticks every 2 seconds for 24/7 practice.",
                lang,
            )
            st.caption(api_desc)
        else:
            prov_keys = list(provider_options.keys())
            cur_prov = st.session_state.get("sim_api_provider_code", "vn_live")
            if cur_prov not in prov_keys:
                cur_prov = "vn_live"
            chosen_prov = st.selectbox(
                tr("Nguồn API chứng khoán Real-Time", "Live Stock API Provider", lang),
                prov_keys,
                index=prov_keys.index(cur_prov),
                format_func=lambda k: provider_options[k],
                key="sim_api_provider_select",
            )
            if chosen_prov != st.session_state.get("sim_api_provider_code"):
                st.session_state["sim_api_provider_code"] = chosen_prov
                provider = _build_provider(chosen_prov)
                st.session_state.pop("sim_last_live_sync_key", None)

    with m3:
        if market_mode == "REAL_MARKET_DATA":
            st.toggle(
                tr("Tự động cập nhật Live (8s)", "Auto-refresh Live (8s)", lang),
                key="sim_real_auto_refresh",
            )
            if st.button(
                tr("Đồng bộ bảng giá 43 mã Live", "Sync all 43 HOSE tickers Live", lang),
                icon=":material/sync:",
                type="primary",
                width="stretch",
                key="sim_sync_board_btn",
            ):
                try:
                    n_synced = provider.sync_board_from_rest()
                    st.success(
                        tr(
                            f"Đã đồng bộ giá thật thời gian thực cho {n_synced} mã HOSE.",
                            f"Synced live real-time prices for {n_synced} HOSE tickers.",
                            lang,
                        )
                    )
                except MarketClientError as exc:
                    st.warning(str(exc))
        else:
            stream_on = st.toggle(
                tr("Tự động chạy nến (2s/tick)", "Auto-stream ticks (2s)", lang),
                key="sim_auto_stream",
            )
            if not stream_on:
                if st.button(
                    tr("Bước giá giả lập (+1 tick)", "Step simulated price (+1 tick)", lang),
                    icon=":material/shuffle:",
                    type="primary",
                    width="stretch",
                    key="sim_step_btn",
                ):
                    updated = provider.step_simulated_market()
                    st.success(tr(f"Đã cập nhật {updated} mã.", f"Updated {updated} tickers.", lang))
                    st.rerun()

board_df = provider.get_market_board(market_mode=market_mode)

# Check if user has older REAL_MARKET_DATA orders stuck while no live API is configured
if not provider.rest_client.is_configured:
    _open_chk = history_repo.list_user_predictions(uid, status="OPEN", limit=100)
    _wait_chk = history_repo.list_user_predictions(uid, status="WAITING_DATA", limit=100)
    _comb_chk = pd.concat([_open_chk, _wait_chk], ignore_index=True)
    _stuck_real = (
        _comb_chk[_comb_chk["market_mode"].astype(str).eq("REAL_MARKET_DATA")]
        if not _comb_chk.empty
        else _comb_chk
    )
    if not _stuck_real.empty:
        stuck_stake_sum = float(_stuck_real["stake_usd"].sum())
        with st.container(border=True):
            c_msg, c_btn = st.columns([2.2, 1], vertical_alignment="center")
            c_msg.warning(
                tr(
                    f"Phát hiện **{len(_stuck_real)} lệnh** (${stuck_stake_sum:,.0f} USD ảo) được đặt trước đó ở **REAL MARKET DATA** khi chưa có API Key nên không có giá mới để quyết toán Thắng/Thua.",
                    f"Found **{len(_stuck_real)} pending orders** (${stuck_stake_sum:,.0f} virtual USD) placed under **REAL MARKET DATA** without a live API key, so they cannot auto-settle.",
                    lang,
                ),
                icon=":material/hourglass_disabled:",
            )
            if c_btn.button(
                tr(f"Hoàn lại ${stuck_stake_sum:,.0f} vào ví", f"Refund ${stuck_stake_sum:,.0f} stake", lang),
                icon=":material/undo:",
                type="primary",
                width="stretch",
                key="sim_refund_stuck_real_top",
            ):
                refunded = 0
                now_ref = datetime.now(timezone.utc)
                for sr in _stuck_real.itertuples(index=False):
                    settle_svc.settle_prediction(
                        int(sr.prediction_id),
                        user_id=uid,
                        settlement_price=float(sr.entry_price),
                        settlement_time_utc=now_ref,
                        settlement_status="REFUNDED_NO_LIVE_API",
                        force_before_expiry=True,
                    )
                    refunded += 1
                st.success(
                    tr(
                        f"Đã hoàn lại 100% vốn cho {refunded} lệnh bị treo vào số dư khả dụng.",
                        f"Refunded 100% stake from {refunded} pending orders back to cash balance.",
                        lang,
                    )
                )
                st.rerun()

# Virtual Account KPI Grid (synced with selected display currency VND/USD)
bal_disp = format_display_money(
    account["cash_balance_usd"],
    base_currency="USD",
    display_currency=disp_cur,
    fx=fx,
    include_base_ref=(disp_cur != "USD"),
)
init_disp = format_display_money(account["initial_capital_usd"], base_currency="USD", display_currency=disp_cur, fx=fx)
pnl_disp = format_display_money(account["net_pnl_usd"], base_currency="USD", display_currency=disp_cur, fx=fx, signed=True)
won_disp = format_display_money(account["total_won_usd"], base_currency="USD", display_currency=disp_cur, fx=fx)
lost_disp = format_display_money(account["total_lost_usd"], base_currency="USD", display_currency=disp_cur, fx=fx)
fx_caption = (
    f"FX 1 USD = {fx.rate:,.0f} VND ({format_timestamp_display(fx.updated_at_utc, tz_name=tz_name, date_format=date_fmt)})"
    if fx.is_available and fx.rate
    else tr("Chưa có tỷ giá FX", "FX rate unavailable", lang)
)

render_kpi_grid([
    {
        "icon": "wallet",
        "label": f"{tr('Số dư tiền ảo', 'Virtual balance', lang)} ({disp_cur})",
        "value": bal_disp,
        "delta": f"{tr('Vốn ban đầu', 'Initial', lang)} {init_disp}",
        "delta_tone": "neu",
        "caption": f"{current_profile['full_name']} · {fx_caption}",
        "variant": "mint",
    },
    {
        "icon": "trending",
        "label": tr("Tổng thắng / Tổng thua", "Net Virtual P&L", lang),
        "value": pnl_disp,
        "delta": f"+{won_disp} / -{lost_disp}",
        "delta_tone": "pos" if account["net_pnl_usd"] >= 0 else "neg",
        "caption": tr("Lãi/lỗ tích lũy tiền ảo", "Cumulative virtual P&L", lang),
    },
    {
        "icon": "activity",
        "label": tr("Tỷ lệ dự đoán đúng", "Prediction Win Rate", lang),
        "value": f"{account['win_rate_pct']:.1f}%",
        "delta": tr(
            f"{account['wins']} thắng · {account['losses']} thua · {account['draws']} hòa",
            f"{account['wins']} W · {account['losses']} L · {account['draws']} D",
            lang,
        ),
        "delta_tone": "pos" if account["win_rate_pct"] >= 50.0 else "neu",
        "caption": tr(
            f"Tổng {account['total_predictions']} lượt đã quyết toán",
            f"{account['total_predictions']} settled predictions",
            lang,
        ),
    },
    {
        "icon": "layers",
        "label": tr("Độ phủ rổ cổ phiếu", "Market Ticker Coverage", lang),
        "value": f"{int(board_df['is_supported'].sum())}/{len(board_df)}",
        "delta": market_mode,
        "delta_tone": "neu",
        "caption": tr("Giá HOSE gốc theo VND (Processed + Staging)", "Native VND quotes (Processed + Staging)", lang),
    },
])

# Section 4.5 Out-of-Capital Screen
if account["is_out_of_capital"]:
    with st.container(border=True):
        st.error(
            tr(
                "Đây là tài khoản mô phỏng. Nạp tiền ở đây chỉ là cấp thêm vốn ảo, không phát sinh thanh toán bằng tiền thật và không có khả năng rút tiền.",
                "This is a simulation account. Topping up adds virtual capital only — no real-money payment and no withdrawal capability.",
                lang,
            ),
            title=tr(
                "Bạn đã hết cơ hội chơi thử nghiệm, hãy nạp tiền để tiếp tục kiếm tiền to",
                "You have run out of virtual trial funds — top up to keep practicing",
                lang,
            ),
            icon=":material/account_balance_wallet:",
        )
        c_topup, c_hist, c_mkt = st.columns(3)
        if c_topup.button(tr("Nạp thêm vốn ảo (+$10,000)", "Add virtual funds (+$10,000)", lang), icon=":material/add_card:", type="primary", width="stretch", key="ooc_topup_btn"):
            acct_svc.top_up_virtual_capital(uid, DEFAULT_VIRTUAL_CAPITAL_USD, note="Cấp lại vốn ảo khi hết số dư")
            st.success(tr("Đã cấp thêm $10,000.00 USD ảo vào tài khoản mô phỏng.", "Added $10,000.00 virtual USD.", lang))
            st.rerun()
        if c_hist.button(tr("Xem lịch sử chơi", "View play history", lang), icon=":material/history:", width="stretch", key="ooc_history_btn"):
            st.session_state["sim_active_tab_id"] = "history"
            st.rerun()
        if c_mkt.button(tr("Quay lại thị trường", "Back to market", lang), icon=":material/candlestick_chart:", width="stretch", key="ooc_market_btn"):
            st.session_state["sim_active_tab_id"] = "market"
            st.rerun()

tab_map = (
    [
        ("market", "Thị trường & Đặt dự đoán"),
        ("history", "Lịch sử & Ví tiền ảo"),
        ("stats", "Thống kê & Bảng xếp hạng"),
        ("api", "Kết nối API & Nhật ký"),
    ]
    if lang == "vi"
    else [
        ("market", "Market & Place Prediction"),
        ("history", "History & Virtual Wallet"),
        ("stats", "Stats & Leaderboard"),
        ("api", "API Status & Logs"),
    ]
)
label_to_id = {lbl: tid for tid, lbl in tab_map}
id_to_label = {tid: lbl for tid, lbl in tab_map}
tab_labels = [lbl for _, lbl in tab_map]
cur_tab_label = id_to_label.get(st.session_state.get("sim_active_tab_id", "market"), tab_labels[0])

active_view = (
    st.segmented_control(
        tr("Phân hệ Stock Prediction Simulator", "Stock Prediction Simulator View", lang),
        tab_labels,
        default=cur_tab_label,
        selection_mode="single",
        key=f"sim_active_tab_ctrl_{lang}_{st.session_state['sim_active_tab_id']}",
    )
    or cur_tab_label
)
st.session_state["sim_active_tab_id"] = label_to_id.get(active_view, "market")

# ==============================================================================
# VIEW 1: LIVE MARKET WATCHLIST, CANDLESTICK CHART & PREDICTION ORDER DESK
# ==============================================================================
if st.session_state["sim_active_tab_id"] == "market":
    left_mkt, right_ticket = st.columns([1.65, 1.05], gap="large")

    tickers_avail = board_df["ticker"].astype(str).tolist()
    default_idx = (
        tickers_avail.index(st.session_state["sim_selected_ticker"])
        if st.session_state["sim_selected_ticker"] in tickers_avail
        else 0
    )

    with left_mkt:
        with st.container(border=True):
            sel_c1, sel_c2 = st.columns([1.35, 1.15], vertical_alignment="bottom")
            selected_ticker = sel_c1.selectbox(
                tr("Chọn cổ phiếu theo dõi", "Select ticker to watch", lang),
                tickers_avail,
                index=default_idx,
                key="sim_ticker_select",
            )
            st.session_state["sim_selected_ticker"] = selected_ticker

            res_map = (
                {"1 phút": ("1", 3), "5 phút": ("5", 5), "15 phút": ("15", 10), "1 ngày": ("1D", 120)}
                if lang == "vi"
                else {"1m": ("1", 3), "5m": ("5", 5), "15m": ("15", 10), "1D": ("1D", 120)}
            )
            res_labels = list(res_map.keys())
            if market_mode == "REAL_MARKET_DATA":
                chosen_res_lbl = (
                    sel_c2.segmented_control(
                        tr("Khung nến Live (DNSE)", "Live Candle Interval", lang),
                        res_labels,
                        default=res_labels[0],
                        selection_mode="single",
                        key=f"sim_res_ctrl_{lang}",
                    )
                    or res_labels[0]
                )
                active_res_code, active_lookback = res_map[chosen_res_lbl]
            else:
                active_res_code, active_lookback = "1", 3

            is_sim_stream = market_mode == "SIMULATED_MARKET" and bool(st.session_state.get("sim_auto_stream", True))
            is_real_stream = market_mode == "REAL_MARKET_DATA" and bool(st.session_state.get("sim_real_auto_refresh", True))
            stream_interval = (
                timedelta(seconds=2)
                if is_sim_stream
                else (timedelta(seconds=8) if is_real_stream else None)
            )

            @st.fragment(run_every=stream_interval)
            def _live_market_chart_panel() -> None:
                live_sync_err = ""
                if is_sim_stream:
                    provider.step_simulated_market(tickers=[selected_ticker], volatility=0.0055)
                elif market_mode == "REAL_MARKET_DATA":
                    sync_sig = f"{selected_ticker}:{active_res_code}:{st.session_state.get('sim_api_provider_code', 'vn_live')}"
                    now_m = time.monotonic()
                    need_replace = st.session_state.get("sim_last_live_sync_key") != sync_sig
                    last_bars_at = float(st.session_state.get("sim_last_bars_fetch_at", 0.0))
                    need_bars = need_replace or ((now_m - last_bars_at) >= 45.0)
                    if need_replace or is_real_stream:
                        try:
                            if need_replace:
                                with st.spinner(
                                    tr(
                                        f"Đang đồng bộ giá trực tiếp {selected_ticker}...",
                                        f"Syncing live quote for {selected_ticker}...",
                                        lang,
                                    )
                                ):
                                    provider.sync_ticker_from_rest(
                                        selected_ticker,
                                        resolution=active_res_code if need_bars else None,
                                        lookback_days=active_lookback,
                                        replace_bars=True,
                                    )
                            else:
                                provider.sync_ticker_from_rest(
                                    selected_ticker,
                                    resolution=active_res_code if need_bars else None,
                                    lookback_days=active_lookback,
                                    replace_bars=False,
                                )
                            st.session_state["sim_last_live_sync_key"] = sync_sig
                            if need_bars:
                                st.session_state["sim_last_bars_fetch_at"] = now_m
                        except MarketClientError as exc:
                            live_sync_err = str(exc)

                newly_settled = settle_svc.settle_due_predictions(provider, user_id=uid, now=datetime.now(timezone.utc))
                if newly_settled:
                    prev_settled = list(st.session_state.get("sim_last_settled") or [])
                    seen_ids = {int(x["prediction_id"]) for x in newly_settled if "prediction_id" in x}
                    merged_settled = list(newly_settled) + [
                        x for x in prev_settled if int(x.get("prediction_id", -1)) not in seen_ids
                    ]
                    st.session_state["sim_last_settled"] = merged_settled[:5]
                    if (is_sim_stream or is_real_stream) and any(str(x.get("status")) in ("WIN", "LOSS", "DRAW") for x in newly_settled):
                        st.rerun()

                if live_sync_err:
                    st.caption(f":material/cloud_off: {live_sync_err}")

                recent_settled = st.session_state.get("sim_last_settled") or []
                if recent_settled:
                    _render_settled_outcome_banner(recent_settled[:3], lang=lang, disp_cur=disp_cur, fx=fx)

                live_acct = acct_svc.get_account(uid, min_stake_usd=rules.min_stake_usd)
                live_bal = format_display_money(live_acct["cash_balance_usd"], base_currency="USD", display_currency=disp_cur, fx=fx)
                q_row_live = provider.cache.get_quote(selected_ticker, market_mode=market_mode)
                bars_df = provider.cache.get_bars(selected_ticker, market_mode=market_mode, limit=60)

                if not q_row_live or not bool(q_row_live.get("is_supported")) or q_row_live.get("last_price") is None:
                    st.warning(
                        tr(
                            f"Mã {selected_ticker} hiện có trạng thái Chưa có dữ liệu (UNAVAILABLE) từ nguồn API; hệ thống không tự tạo giá.",
                            f"Ticker {selected_ticker} is currently UNAVAILABLE from API; no synthetic quote generated.",
                            lang,
                        ),
                        icon=":material/warning:",
                    )
                    return

                q_last = float(q_row_live["last_price"])
                q_ref = float(q_row_live.get("ref_price") or q_last)
                q_chg = float(q_row_live.get("change_pct") or 0.0)
                q_high = float(q_row_live.get("high_price") or q_last)
                q_low = float(q_row_live.get("low_price") or q_last)
                q_vol = int(round(float(q_row_live.get("volume") or 0.0)))
                q_src = str(q_row_live.get("source") or "")
                q_upd_disp = format_timestamp_display(
                    q_row_live.get("updated_at_utc"),
                    tz_name=tz_name,
                    date_format=date_fmt,
                    with_time=True,
                )
                if is_sim_stream:
                    stream_tag = '<span style="background:rgba(16,185,129,0.18);color:#10B981;padding:2px 8px;border-radius:999px;font-weight:700;font-size:0.72rem;">LIVE STREAM (SIM)</span>'
                elif market_mode == "REAL_MARKET_DATA" and str(q_row_live.get("data_status")) == "REAL_TIME":
                    stream_tag = f'<span style="background:rgba(16,185,129,0.18);color:#10B981;padding:2px 8px;border-radius:999px;font-weight:700;font-size:0.72rem;">LIVE · {q_src}</span>'
                else:
                    stream_tag = f'<span style="background:rgba(100,116,139,0.18);color:var(--sv-muted);padding:2px 8px;border-radius:999px;font-weight:600;font-size:0.72rem;">{q_row_live.get("data_status", "HISTORICAL")}</span>'
                px_color = "#10B981" if q_chg > 0 else ("#EF4444" if q_chg < 0 else "#EAB308")
                st.html(f"""
                <div style="display:flex;flex-wrap:wrap;gap:10px;align-items:center;justify-content:space-between;background:var(--sv-soft);border:1px solid var(--sv-border);color:var(--sv-ink);border-radius:12px;padding:0.65rem 0.9rem;margin-bottom:0.75rem;font-size:0.82rem;">
                  <div style="display:flex;flex-wrap:wrap;gap:10px;align-items:center;">
                    <span><b>{selected_ticker}:</b> <span style="font-size:1.1rem;font-weight:750;color:{px_color};">{q_last:,.0f} đ</span> <span style="color:{px_color};font-weight:650;">({q_chg:+.2f}%)</span></span>
                    {stream_tag}
                    <span style="color:var(--sv-border);">|</span>
                    <span><b>{tr('TC', 'Ref', lang)}:</b> {q_ref:,.0f}</span>
                    <span><b>{tr('Trần', 'Ceil', lang)}:</b> {float(q_row_live.get('ceiling_price') or 0):,.0f}</span>
                    <span><b>{tr('Sàn', 'Floor', lang)}:</b> {float(q_row_live.get('floor_price') or 0):,.0f}</span>
                    <span><b>{tr('KLGD', 'Vol', lang)}:</b> {q_vol:,}</span>
                  </div>
                  <div style="font-weight:650;color:var(--sv-ink);font-size:0.78rem;">
                    {q_upd_disp} · {tr('Số dư', 'Balance', lang)}: {live_bal} · {live_acct['wins']}W/{live_acct['losses']}L
                  </div>
                </div>
                """)

                open_all = history_repo.list_user_predictions(uid, status="OPEN", limit=30)
                open_sym = open_all[open_all["ticker"].astype(str).eq(selected_ticker)] if not open_all.empty else open_all

                if not bars_df.empty:
                    plot_bars = bars_df.tail(55).reset_index(drop=True)
                    x_labels = _format_bar_labels(plot_bars["Date"], tz_name=tz_name)
                    hlines: list[dict[str, Any]] = [
                        {
                            "y": q_last,
                            "color": "#475569",
                            "width": 1.3,
                            "dash": "dotted",
                            "label": f"{tr('Hiện tại', 'Live', lang)}: {q_last:,.0f} đ",
                            "position": "insideEndBottom",
                        }
                    ]
                    if not open_sym.empty:
                        now_utc_cmp = datetime.now(timezone.utc)
                        # Group overlapping predictions at the same price level so chart labels never collide
                        grouped_levels: dict[int, list[Any]] = {}
                        for b in open_sym.itertuples(index=False):
                            lvl = int(round(float(b.entry_price)))
                            grouped_levels.setdefault(lvl, []).append(b)
                        positions = ["insideStartTop", "insideEndTop", "insideMiddleTop"]
                        for idx_lvl, (lvl_px, orders_at_lvl) in enumerate(list(grouped_levels.items())[:4]):
                            lead = orders_at_lvl[0]
                            e_px = float(lead.entry_price)
                            b_dir = str(lead.direction).upper()
                            is_win_now = (q_last > e_px) if b_dir == "UP" else (q_last < e_px)
                            is_tie_now = abs(q_last - e_px) < 1e-6
                            line_col = "#64748B" if is_tie_now else ("#10B981" if is_win_now else "#DC2626")
                            state_txt = tr("HÒA", "TIE", lang) if is_tie_now else (tr("ĐANG THẮNG", "WINNING", lang) if is_win_now else tr("ĐANG THUA", "LOSING", lang))
                            rem_s = min(
                                max(0, int((pd.Timestamp(o.expires_at_utc) - pd.Timestamp(now_utc_cmp)).total_seconds()))
                                for o in orders_at_lvl
                            )
                            if len(orders_at_lvl) > 1:
                                lbl_txt = f"#{int(lead.prediction_id)} (+{len(orders_at_lvl)-1}) {b_dir} @ {e_px:,.0f} · {state_txt} ({rem_s}s)"
                            else:
                                lbl_txt = f"#{int(lead.prediction_id)} {b_dir} @ {e_px:,.0f} · {state_txt} ({rem_s}s)"
                            hlines.append(
                                {
                                    "y": e_px,
                                    "color": line_col,
                                    "width": 2.0,
                                    "dash": "dashed",
                                    "label": lbl_txt,
                                    "position": positions[idx_lvl % len(positions)],
                                }
                            )
                    render_echarts_candlestick(
                        plot_bars,
                        x_labels=x_labels,
                        price_scale=1.0,
                        hlines=hlines,
                        price_title=tr("Giá (VND)", "Price (VND)", lang),
                        volume_title=tr("KLGD", "Volume", lang),
                        height=440,
                        alt=tr(
                            f"Biểu đồ nến Candlestick trực tiếp và vạch giá đặt dự đoán của {selected_ticker}",
                            f"Live Candlestick chart with entry-price win/loss lines for {selected_ticker}",
                            lang,
                        ),
                        key=f"sim_live_candle_{selected_ticker}",
                    )

                # Live Open Bets Scoreboard right below chart so user sees exact WIN/LOSS & countdown!
                if not open_all.empty:
                    now_utc_tbl = datetime.now(timezone.utc)
                    live_cards: list[str] = []
                    for row in open_all.itertuples(index=False):
                        sym_r = str(row.ticker)
                        q_r = provider.cache.get_quote(sym_r, market_mode=str(row.market_mode))
                        cur_px = float(q_r["last_price"]) if (q_r and q_r.get("last_price")) else float(row.entry_price)
                        ent_px = float(row.entry_price)
                        pct_move = ((cur_px - ent_px) / ent_px * 100.0) if ent_px > 0 else 0.0
                        dir_r = str(row.direction).upper()
                        win_now = (cur_px > ent_px) if dir_r == "UP" else (cur_px < ent_px)
                        tie_now = abs(cur_px - ent_px) < 1e-6
                        rem_sec = max(0, int((pd.Timestamp(row.expires_at_utc) - pd.Timestamp(now_utc_tbl)).total_seconds()))
                        bg = "#F1F5F9" if tie_now else ("#ECFDF5" if win_now else "#FEF2F2")
                        fg = "#475569" if tie_now else ("#0F7B4D" if win_now else "#DC2626")
                        badge = tr("ĐANG HÒA", "TIE", lang) if tie_now else (
                            tr(f"ĐANG THẮNG (+${float(row.stake_usd)*float(row.reward_rate):,.2f})", f"WINNING (+${float(row.stake_usd)*float(row.reward_rate):,.2f})", lang)
                            if win_now
                            else tr(f"ĐANG THUA (-${float(row.stake_usd):,.2f})", f"LOSING (-${float(row.stake_usd):,.2f})", lang)
                        )
                        live_cards.append(
                            f'<div style="display:flex;justify-content:space-between;align-items:center;gap:8px;background:{bg};border:1px solid {fg}33;border-radius:10px;padding:0.45rem 0.75rem;margin-top:0.4rem;font-size:0.8rem;">'
                            f'<span><b>#{int(row.prediction_id)} {sym_r} {dir_r}</b> · {tr("Vào", "Entry", lang)}: {ent_px:,.0f} → {tr("Hiện tại", "Now", lang)}: <b>{cur_px:,.0f} đ</b> ({pct_move:+.2f}%)</span>'
                            f'<span style="color:{fg};font-weight:750;">{badge} · ⏱ {rem_sec}s</span>'
                            f'</div>'
                        )
                    st.html(
                        f'<div style="margin-top:0.25rem;"><div style="font-size:0.78rem;font-weight:700;color:#334155;">'
                        f'{tr("Lệnh đang chạy — So sánh giá hiện tại với giá đặt (xanh = đang thắng, đỏ = đang thua):", "Live Open Positions — Entry vs Live Price (Green = Winning, Red = Losing):", lang)}'
                        f'</div>{"".join(live_cards)}</div>'
                    )

            _live_market_chart_panel()

        st.space("small")
        with st.container(border=True):
            render_section_heading(
                tr("Bảng giá cổ phiếu HOSE (43 mã)", "HOSE Watchlist (43 Stocks)", lang),
                tr(
                    f"Hiển thị từ cache `{market_mode}`; mã thiếu dữ liệu được đánh dấu UNAVAILABLE.",
                    f"Loaded from `{market_mode}` cache; unsupported tickers remain marked UNAVAILABLE.",
                    lang,
                ),
            )
            display_board = board_df[
                [
                    "ticker",
                    "last_price",
                    "change_pct",
                    "ref_price",
                    "ceiling_price",
                    "floor_price",
                    "high_price",
                    "low_price",
                    "volume",
                    "data_status",
                    "updated_at_utc",
                ]
            ].rename(
                columns={
                    "ticker": tr("Mã CP", "Ticker", lang),
                    "last_price": tr("Giá hiện tại", "Last Price", lang),
                    "change_pct": tr("% Thay đổi", "% Change", lang),
                    "ref_price": tr("Tham chiếu", "Ref", lang),
                    "ceiling_price": tr("Trần", "Ceiling", lang),
                    "floor_price": tr("Sàn", "Floor", lang),
                    "high_price": tr("Cao nhất", "High", lang),
                    "low_price": tr("Thấp nhất", "Low", lang),
                    "volume": tr("Khối lượng", "Volume", lang),
                    "data_status": tr("Trạng thái dữ liệu", "Data Status", lang),
                    "updated_at_utc": tr("Cập nhật (UTC)", "Updated (UTC)", lang),
                }
            )
            st.dataframe(
                display_board,
                hide_index=True,
                width="stretch",
                height=340,
                alt=tr(
                    "Bảng giá thị trường 43 mã cổ phiếu HOSE kèm giá tham chiếu, trần sàn, khối lượng và trạng thái dữ liệu",
                    "HOSE 43-stock watchlist with reference, ceiling/floor, volume, and data status",
                    lang,
                ),
            )

    with right_ticket:
        with st.container(border=True):
            render_section_heading(
                tr("Đặt dự đoán UP / DOWN", "Place UP / DOWN Prediction", lang),
                tr(
                    "Không thể chỉnh sửa sau khi xác nhận; tự động quyết toán khi hết giờ.",
                    "Locked once confirmed; settles automatically at expiration without double-settlement.",
                    lang,
                ),
            )
            real_mode_unconfigured = market_mode == "REAL_MARKET_DATA" and not provider.rest_client.is_configured
            if real_mode_unconfigured:
                st.warning(
                    tr(
                        "REAL MARKET DATA chưa có API Key live nên giá đang đứng im ở mốc lịch sử, không thể phân định Thắng/Thua. Hãy chuyển sang SIMULATED MARKET để thực hành nến chạy trực tiếp.",
                        "REAL MARKET DATA has no live API key configured, so historical prices cannot advance to settle WIN/LOSS. Switch to SIMULATED MARKET for live animated candles.",
                        lang,
                    ),
                    icon=":material/warning:",
                )
                if st.button(
                    tr("Chuyển sang SIMULATED MARKET để chơi ngay", "Switch to SIMULATED MARKET & Play Now", lang),
                    icon=":material/play_circle:",
                    type="primary",
                    width="stretch",
                    key="sim_ticket_switch_sim",
                ):
                    st.session_state["sim_market_mode_code"] = "SIMULATED_MARKET"
                    st.rerun()
            q_row = board_df[board_df["ticker"].eq(selected_ticker)].iloc[0]
            if market_mode == "SIMULATED_MARKET":
                horizon_labels = (
                    {
                        "30 giây (Chơi thử nhanh)": "30s",
                        "1 phút": "1m",
                        "5 phút": "5m",
                        "15 phút": "15m",
                        "30 phút": "30m",
                        "Đến cuối phiên": "EOD",
                    }
                    if lang == "vi"
                    else {
                        "30 seconds (Quick practice)": "30s",
                        "1 minute": "1m",
                        "5 minutes": "5m",
                        "15 minutes": "15m",
                        "30 minutes": "30m",
                        "End of Session (EOD)": "EOD",
                    }
                )
            else:
                horizon_labels = (
                    {
                        "1 phút": "1m",
                        "5 phút": "5m",
                        "15 phút": "15m",
                        "30 phút": "30m",
                        "Đến cuối phiên": "EOD",
                    }
                    if lang == "vi"
                    else {
                        "1 minute": "1m",
                        "5 minutes": "5m",
                        "15 minutes": "15m",
                        "30 minutes": "30m",
                        "End of Session (EOD)": "EOD",
                    }
                )

            dir_opts = ["UP · Giá tăng", "DOWN · Giá giảm"] if lang == "vi" else ["UP · Price Rises", "DOWN · Price Drops"]
            direction_choice = st.segmented_control(
                tr("Hướng dự đoán", "Prediction direction", lang),
                dir_opts,
                default=dir_opts[0],
                selection_mode="single",
                key=f"sim_direction_ctrl_{lang}",
            ) or dir_opts[0]
            dir_code = "UP" if direction_choice.startswith("UP") else "DOWN"

            horizon_label = st.selectbox(
                tr("Khung thời gian dự đoán", "Prediction timeframe", lang),
                list(horizon_labels.keys()),
                index=0,
                key=f"sim_horizon_select_{market_mode}_{lang}",
            )
            horizon_code = horizon_labels[horizon_label]

            max_allowed = max(rules.min_stake_usd, min(rules.max_stake_usd, float(account["cash_balance_usd"])))
            stake_usd = st.number_input(
                tr("Số vốn ảo tham gia (USD)", "Virtual stake amount (USD)", lang),
                min_value=rules.min_stake_usd,
                max_value=max_allowed,
                value=min(100.0, max_allowed),
                step=10.0,
                key="sim_stake_input",
            )

            preview = pred_svc.preview_payout(stake_usd)
            st.html(f"""
            <div style="background:var(--sv-coral-soft);border:1px solid var(--sv-coral-border);color:var(--sv-ink);border-radius:12px;padding:0.75rem 0.9rem;margin:0.5rem 0 0.85rem;font-size:0.81rem;line-height:1.55;">
              <div><b>{tr('Cách phân định Thắng / Thua công khai:', 'Transparent Win / Loss Rules:', lang)}</b></div>
              <div>• {tr('Khi hết giờ', 'At expiry')}: <b>UP</b> {tr('thắng nếu Giá chốt > Giá đặt', 'wins if Close > Entry', lang)}; <b>DOWN</b> {tr('thắng nếu Giá chốt < Giá đặt', 'wins if Close < Entry', lang)}.</div>
              <div>• {tr('Dự đoán đúng: nhận lại', 'Correct call: return', lang)} <b>${preview['stake_usd']:,.2f}</b> + <b>${preview['win_reward_usd']:,.2f}</b> ({tr('thưởng', 'reward', lang)} <b>+{preview['reward_rate_pct']:.0f}%</b> = <b>${preview['win_total_return_usd']:,.2f}</b>).</div>
              <div>• {tr('Dự đoán sai: trừ', 'Incorrect call: lose', lang)} <b>${preview['loss_penalty_usd']:,.2f}</b> {tr('vốn tham gia', 'stake', lang)}.</div>
              <div>• {tr('Hòa (biến động ≤', 'Draw (move ≤', lang)} ±{preview['draw_threshold_pct']:.2f}%): {tr('hoàn lại 100% vốn', '100% stake refunded', lang)}.</div>
              <div style="color:#64748B;margin-top:4px;">{tr('Lưu ý: Đây là mô phỏng tiền ảo, không cam kết lợi nhuận hay tỷ lệ thắng.', 'Note: Virtual funds simulation only; no guaranteed win rate or profit.', lang)}</div>
            </div>
            """)

            with st.form("sim_place_prediction_form"):
                note_input = st.text_input(
                    tr("Ghi chú phân tích", "Prediction note", lang),
                    value=tr("Dự đoán mô phỏng theo biến động ngắn hạn", "Short-horizon simulated prediction", lang),
                )
                submit_pred = st.form_submit_button(
                    tr(
                        f"Xác nhận đặt {dir_code} · {selected_ticker} (${stake_usd:,.0f})",
                        f"Confirm {dir_code} · {selected_ticker} (${stake_usd:,.0f})",
                        lang,
                    ),
                    icon=":material/check_circle:",
                    type="primary",
                    width="stretch",
                    disabled=account["is_out_of_capital"] or real_mode_unconfigured,
                )

            if submit_pred:
                try:
                    if not bool(q_row["is_supported"]) or pd.isna(q_row["last_price"]):
                        raise SimulatorError(tr(f"Mã {selected_ticker} chưa có giá hợp lệ để đặt dự đoán.", f"No valid price for {selected_ticker}.", lang))
                    now_utc = datetime.now(timezone.utc)
                    expires_utc, _ = compute_prediction_expiry(
                        horizon_code,
                        now=now_utc,
                        market_mode=market_mode,
                    )
                    placed = pred_svc.place_prediction(
                        user_id=uid,
                        ticker=selected_ticker,
                        direction=dir_code,
                        horizon_code=horizon_code,
                        stake_usd=stake_usd,
                        entry_price=float(q_row["last_price"]),
                        entry_time_utc=now_utc,
                        expires_at_utc=expires_utc,
                        data_timestamp_utc=str(q_row["updated_at_utc"]),
                        market_mode=market_mode,
                        data_status=str(q_row["data_status"]),
                        note=note_input,
                    )
                    st.success(
                        tr(
                            f"Đã khóa dự đoán #{placed['prediction_id']}: {placed['direction']} {placed['ticker']} tại giá {placed['entry_price']:,.0f} đ (${placed['stake_usd']:,.2f} USD ảo).",
                            f"Locked #{placed['prediction_id']}: {placed['direction']} {placed['ticker']} @ {placed['entry_price']:,.0f} đ (${placed['stake_usd']:,.2f} virtual USD).",
                            lang,
                        )
                    )
                    st.rerun()
                except (SimulatorError, ValueError) as exc:
                    st.error(str(exc))

        st.space("small")
        with st.container(border=True):
            render_section_heading(
                tr("Phiên dự đoán đang mở / chờ dữ liệu", "Open / Waiting-Data Predictions", lang),
                tr(
                    "Nếu mất kết nối hoặc thiếu giá kết thúc hợp lệ, phiên sẽ giữ trạng thái WAITING_DATA thay vì tự thắng/thua.",
                    "Missing or disconnected settlement prices keep status in WAITING_DATA instead of auto-resolving.",
                    lang,
                ),
            )
            open_df = history_repo.list_user_predictions(uid, status="OPEN", limit=50)
            wait_df = history_repo.list_user_predictions(uid, status="WAITING_DATA", limit=50)
            active_df = pd.concat([open_df, wait_df], ignore_index=True)

            b1, b2 = st.columns(2)
            if b1.button(tr("Kiểm tra & Quyết toán đến hạn", "Settle Due Orders", lang), icon=":material/gavel:", width="stretch", key="sim_settle_due_btn"):
                settled_list = settle_svc.settle_due_predictions(provider, user_id=uid, now=datetime.now(timezone.utc))
                if settled_list:
                    st.session_state["sim_last_settled"] = settled_list
                st.info(tr(f"Đã kiểm tra {len(settled_list)} dự đoán đến hạn.", f"Checked {len(settled_list)} due predictions.", lang))
                st.rerun()
            if market_mode == "SIMULATED_MARKET":
                if b2.button(tr("Bước giá & Quyết toán ngay (Sim)", "Step & Settle Now (Sim)", lang), icon=":material/fast_forward:", width="stretch", key="sim_fast_settle_btn"):
                    provider.step_simulated_market(volatility=0.006)
                    due_rows = history_repo.list_user_predictions(uid, status="OPEN", limit=100)
                    settled_now = []
                    for r in due_rows.itertuples(index=False):
                        if str(r.market_mode) == "SIMULATED_MARKET":
                            px, upd_iso, st_stat = provider.get_valid_settlement_price(str(r.ticker), market_mode="SIMULATED_MARKET")
                            res_row = settle_svc.settle_prediction(
                                int(r.prediction_id),
                                user_id=uid,
                                settlement_price=px,
                                settlement_time_utc=upd_iso or (datetime.now(timezone.utc) + timedelta(hours=2)),
                                settlement_status=st_stat,
                                force_before_expiry=True,
                            )
                            settled_now.append(res_row)
                    if settled_now:
                        st.session_state["sim_last_settled"] = settled_now
                    st.success(tr(f"Đã bước giá SIMULATED MARKET và quyết toán {len(settled_now)} phiên.", f"Stepped SIMULATED MARKET and settled {len(settled_now)} positions.", lang))
                    st.rerun()

            if active_df.empty:
                st.caption(tr("Không có dự đoán nào đang mở.", "No open predictions right now.", lang))
            else:
                st.dataframe(
                    active_df[["prediction_id", "ticker", "direction", "horizon_code", "entry_price", "stake_usd", "status", "expires_at_utc"]],
                    hide_index=True,
                    width="stretch",
                    alt=tr("Danh sách các dự đoán đang mở hoặc đang chờ dữ liệu kết thúc", "Open and waiting-data predictions table", lang),
                )

        with st.expander(tr("Cấp thêm vốn ảo mô phỏng (Không phải tiền thật)", "Top up virtual practice funds (Not real money)", lang), icon=":material/add_card:"):
            st.caption(
                tr(
                    "Đây là tài khoản mô phỏng. Nạp tiền ở đây chỉ là cấp thêm vốn ảo, không phát sinh thanh toán bằng tiền thật và không có khả năng rút tiền.",
                    "Simulation account only. Topping up adds virtual funds with zero real-money payment or withdrawal.",
                    lang,
                )
            )
            with st.form("sim_topup_form"):
                topup_amt = st.number_input(
                    tr("Số USD ảo nạp thêm", "Virtual USD to add", lang),
                    min_value=10.0,
                    max_value=100_000.0,
                    value=5_000.0,
                    step=500.0,
                )
                topup_btn = st.form_submit_button(tr("Nạp thêm vốn ảo", "Add virtual funds", lang), icon=":material/add_card:", width="stretch")
                if topup_btn:
                    acct_svc.top_up_virtual_capital(uid, topup_amt)
                    st.success(tr(f"Đã cộng ${topup_amt:,.2f} USD ảo.", f"Added ${topup_amt:,.2f} virtual USD.", lang))
                    st.rerun()

# ==============================================================================
# VIEW 2: PREDICTION HISTORY & ISOLATED VIRTUAL CASH LEDGER
# ==============================================================================
elif st.session_state["sim_active_tab_id"] == "history":
    with st.container(border=True):
        render_section_heading(
            tr("Lịch sử dự đoán của tài khoản hiện tại", "Prediction History for Current Account", lang),
            tr(
                f"Cách ly nghiêm ngặt theo User ID `{uid}` — không truy cập được lịch sử của người dùng khác.",
                f"Strictly isolated by User ID `{uid}` — no cross-account data visibility.",
                lang,
            ),
        )
        all_opt = "Tất cả" if lang == "vi" else "All"
        status_filter = st.selectbox(
            tr("Lọc trạng thái", "Filter status", lang),
            [all_opt, "OPEN", "WAITING_DATA", "WIN", "LOSS", "DRAW"],
            key=f"sim_hist_filter_{lang}",
        )
        hist_df = history_repo.list_user_predictions(
            uid,
            status=None if status_filter == all_opt else status_filter,
            limit=300,
        )
        if hist_df.empty:
            st.caption(tr("Chưa có lượt dự đoán nào được ghi nhận.", "No prediction entries recorded yet.", lang))
        else:
            disp_hist = hist_df.copy()
            col_time = tr("Thời gian đặt", "Placed At", lang)
            col_stake = f"{tr('Vốn', 'Stake', lang)} ({disp_cur})"
            col_pnl = f"{tr('Lãi/Lỗ', 'P&L', lang)} ({disp_cur})"
            disp_hist[col_time] = disp_hist["entry_time_utc"].map(
                lambda x: format_timestamp_display(x, tz_name=tz_name, date_format=date_fmt)
            )
            disp_hist[col_stake] = disp_hist["stake_usd"].map(
                lambda x: format_display_money(float(x), base_currency="USD", display_currency=disp_cur, fx=fx)
            )
            disp_hist[col_pnl] = disp_hist["net_pnl_usd"].map(
                lambda x: "—" if pd.isna(x) else format_display_money(float(x), base_currency="USD", display_currency=disp_cur, fx=fx, signed=True)
            )
            st.dataframe(
                disp_hist[["prediction_id", "ticker", "direction", "horizon_code", "market_mode", "entry_price", col_stake, "status", "settlement_price", col_pnl, col_time]],
                hide_index=True,
                width="stretch",
                alt=tr("Lịch sử chi tiết các lượt dự đoán UP DOWN của tài khoản hiện tại", "Detailed UP/DOWN prediction history for current user", lang),
            )
            st.download_button(
                tr("Tải lịch sử dự đoán CSV", "Download prediction history CSV", lang),
                hist_df.to_csv(index=False).encode("utf-8-sig"),
                "prediction_simulator_history.csv",
                "text/csv",
                icon=":material/download:",
            )

    st.space("small")
    with st.container(border=True):
        render_section_heading(
            tr("Sổ cái biến động tiền ảo (Audit Ledger)", "Virtual Cash Audit Ledger", lang),
            tr("Mọi thao tác cộng/trừ đều nằm trong SQLite transaction.", "Every credit and debit executes inside an atomic SQLite transaction.", lang),
        )
        ledger_df = history_repo.list_cash_ledger(uid, limit=200)
        if not ledger_df.empty:
            ledger_disp = ledger_df.copy()
            col_lt = tr("Thời gian", "Time", lang)
            col_la = f"{tr('Số tiền', 'Amount', lang)} ({disp_cur})"
            col_lb = f"{tr('Số dư sau', 'Balance After', lang)} ({disp_cur})"
            ledger_disp[col_lt] = ledger_disp["created_at_utc"].map(
                lambda x: format_timestamp_display(x, tz_name=tz_name, date_format=date_fmt)
            )
            ledger_disp[col_la] = ledger_disp["amount_usd"].map(
                lambda x: format_display_money(float(x), base_currency="USD", display_currency=disp_cur, fx=fx, signed=True)
            )
            ledger_disp[col_lb] = ledger_disp["balance_after_usd"].map(
                lambda x: format_display_money(float(x), base_currency="USD", display_currency=disp_cur, fx=fx)
            )
            ledger_df = ledger_disp[["ledger_id", "movement_type", col_la, col_lb, "note", col_lt]]
        st.dataframe(
            ledger_df,
            hide_index=True,
            width="stretch",
            alt=tr("Sổ cái giao dịch tiền ảo chi tiết của tài khoản hiện tại", "Detailed virtual cash ledger for current user", lang),
        )

# ==============================================================================
# VIEW 3: DAILY/WEEKLY PERFORMANCE & FAIR DEMO LEADERBOARD
# ==============================================================================
elif st.session_state["sim_active_tab_id"] == "stats":
    c_day, c_week = st.columns(2, gap="large")
    with c_day:
        with st.container(border=True):
            render_section_heading(
                tr("Hiệu suất theo ngày", "Daily Performance", lang),
                tr("Tổng lượt, tỷ lệ đúng và lãi/lỗ ròng theo ngày.", "Daily predictions, accuracy rate, and net P&L.", lang),
            )
            daily_perf = history_repo.performance_by_period(uid, freq="day")
            if daily_perf.empty:
                st.caption(tr("Chưa có dữ liệu đã quyết toán.", "No settled trades yet.", lang))
            else:
                if disp_cur == "VND" and fx.is_available and fx.rate:
                    daily_perf[f"Lãi/Lỗ ({disp_cur})"] = daily_perf["Lãi/Lỗ (USD)"].map(
                        lambda x: format_display_money(float(x), base_currency="USD", display_currency="VND", fx=fx, signed=True)
                    )
                st.dataframe(daily_perf, hide_index=True, width="stretch", alt=tr("Hiệu suất dự đoán theo từng ngày", "Daily prediction performance table", lang))
    with c_week:
        with st.container(border=True):
            render_section_heading(
                tr("Hiệu suất theo tuần", "Weekly Performance", lang),
                tr("Tổng hợp theo tuần ISO.", "Aggregated by ISO calendar week.", lang),
            )
            weekly_perf = history_repo.performance_by_period(uid, freq="week")
            if weekly_perf.empty:
                st.caption(tr("Chưa có dữ liệu đã quyết toán theo tuần.", "No weekly settled trades yet.", lang))
            else:
                if disp_cur == "VND" and fx.is_available and fx.rate:
                    weekly_perf[f"Lãi/Lỗ ({disp_cur})"] = weekly_perf["Lãi/Lỗ (USD)"].map(
                        lambda x: format_display_money(float(x), base_currency="USD", display_currency="VND", fx=fx, signed=True)
                    )
                st.dataframe(weekly_perf, hide_index=True, width="stretch", alt=tr("Hiệu suất dự đoán theo từng tuần", "Weekly prediction performance table", lang))

    st.space("small")
    with st.container(border=True):
        render_section_heading(
            tr("Bảng xếp hạng tài khoản mô phỏng (Leaderboard)", "Demo Account Leaderboard", lang),
            tr(
                "Hiển thị đồng thời Lãi/Lỗ ròng, Tỷ lệ dự đoán đúng (%) và Số lượt tham gia để đánh giá công bằng.",
                "Ranks accounts while displaying Win Rate (%) and Participation Count side-by-side for fair comparison.",
                lang,
            ),
        )
        lb_df = history_repo.get_leaderboard(limit=50)
        if not lb_df.empty and disp_cur == "VND" and fx.is_available and fx.rate:
            lb_df["Lãi/Lỗ ròng (VND)"] = lb_df["Lãi/Lỗ ròng (USD)"].map(
                lambda x: round(convert_amount(float(x), from_currency="USD", to_currency="VND", rate_usd_vnd=fx.rate), 0)
            )
            lb_df["Số dư hiện tại (VND)"] = lb_df["Số dư hiện tại (USD)"].map(
                lambda x: round(convert_amount(float(x), from_currency="USD", to_currency="VND", rate_usd_vnd=fx.rate), 0)
            )
        st.dataframe(
            lb_df,
            hide_index=True,
            width="stretch",
            alt=tr("Bảng xếp hạng các tài khoản mô phỏng kèm tỷ lệ đúng và số lượt tham gia", "Demo leaderboard with win rate and prediction counts", lang),
        )

# ==============================================================================
# VIEW 4: API STATUS, RATE LIMIT & DATA STREAM AUDIT
# ==============================================================================
else:
    with st.container(border=True):
        render_section_heading(
            tr("Trạng thái kết nối thị trường & Bảo mật khóa API", "Market Data Connection Status & API Security", lang),
            tr(
                "API Key được đọc từ biến môi trường hoặc st.secrets; nhật ký che toàn bộ chuỗi bí mật.",
                "API Keys are loaded exclusively from env vars or st.secrets; connection logs mask all secret strings.",
                lang,
            ),
        )
        c1, c2, c3 = st.columns(3)
        c1.metric(
            "REST API Provider",
            provider_options.get(
                provider.rest_client.config.provider,
                provider.rest_client.config.provider.upper(),
            )
            if provider.rest_client.is_configured and provider.rest_client.config
            else tr("Chưa cấu hình", "Not configured", lang),
        )
        c2.metric(
            tr("Trạng thái nguồn Live", "Live Feed Status", lang),
            "CONNECTED · LIVE" if provider.rest_client.is_configured else "DISCONNECTED",
        )
        c3.metric(tr("Research Data (43 mã)", "Research Data (43 tickers)", lang), tr("Độc lập · Chỉ đọc", "Isolated · Read-only", lang))

        st.space("small")
        st.markdown(
            tr(
                "**Các nguồn API chứng khoán Việt Nam chính thống đã tích hợp (không cần trả phí):**\n"
                "- **Vietcap Securities (VCI)** — `trading.vietcap.com.vn/api/price/symbols/getList`: Bảng giá khớp lệnh HOSE thời gian thực (đồng bộ 43 mã trong 1 request).\n"
                "- **DNSE Securities (EntradeX)** — `services.entrade.com.vn/chart-api/v2/ohlcs/stock`: Nến OHLCV thời gian thực theo khung 1 phút, 5 phút, 15 phút và 1 ngày.\n"
                "- **SSI Securities (iBoard)** — `iboard-query.ssi.com.vn/stock`: Bảng giá iBoard HOSE trực tuyến làm nguồn dự phòng tự động (failover).",
                "**Integrated Official Vietnamese Brokerage Live APIs (Keyless, Read-Only):**\n"
                "- **Vietcap Securities (VCI)** — `trading.vietcap.com.vn/api/price/symbols/getList`: Real-time HOSE matched price board (batch-syncs all 43 tickers in 1 call).\n"
                "- **DNSE Securities (EntradeX)** — `services.entrade.com.vn/chart-api/v2/ohlcs/stock`: Live 1m / 5m / 15m / 1D intraday OHLCV candlesticks.\n"
                "- **SSI Securities (iBoard)** — `iboard-query.ssi.com.vn/stock`: Official SSI iBoard live feed used for direct queries and automatic failover.",
                lang,
            )
        )
        if st.button(
            tr("Kiểm tra kết nối trực tiếp (FPT)", "Test Live API Connection (FPT)", lang),
            icon=":material/network_check:",
            type="primary",
            key="sim_test_live_api_btn",
        ):
            try:
                q_test = provider.sync_ticker_from_rest("FPT", resolution="1", lookback_days=3)
                st.success(
                    tr(
                        f"Kết nối thành công! FPT: **{q_test['last_price']:,.0f} đ** · Nguồn: {q_test['source']} · Trạng thái: `{q_test['data_status']}`",
                        f"Connected! FPT: **{q_test['last_price']:,.0f} VND** · Source: {q_test['source']} · Status: `{q_test['data_status']}`",
                        lang,
                    )
                )
            except MarketClientError as exc:
                st.error(str(exc))

    st.space("small")
    with st.container(border=True):
        render_section_heading(
            tr("Nhật ký đồng bộ và lỗi kết nối", "Market Sync & Connection Logs", lang),
            tr("Lưu trong bảng market_sync_logs của SQLite trading_market.db.", "Stored in `market_sync_logs` table of SQLite `trading_market.db`.", lang),
        )
        logs_df = provider.cache.list_logs(limit=50)
        if logs_df.empty:
            st.caption(tr("Chưa có nhật ký đồng bộ API nào.", "No API sync logs yet.", lang))
        else:
            st.dataframe(logs_df, hide_index=True, width="stretch", alt=tr("Nhật ký kết nối và đồng bộ dữ liệu thị trường", "Market data connection and sync logs", lang))
