"""Account profile header widget and 7-item Account Menu dialogs for HOSE Analytics."""
from __future__ import annotations

from html import escape
from typing import Any

import pandas as pd
import streamlit as st

from src.auth import AuthError, AuthService, OAUTH_PROVIDERS, build_oauth_authorize_url, get_oauth_config
from src.currency import convert_amount, format_display_money, get_active_fx_rate
from src.i18n import COUNTRY_LABELS, t
from src.preferences import PreferencesService, format_timestamp_display
from src.simulator import (
    DEFAULT_SIMULATOR_DB,
    PaperAccountService,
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


def _dismiss_account_dialog() -> None:
    st.session_state["acct_dialog_section"] = None


def build_play_history_display_rows(
    view: pd.DataFrame,
    ledger: pd.DataFrame,
    *,
    lang: str,
    cur_code: str,
    tz_name: str,
    date_fmt: str,
    fx: Any,
) -> list[dict[str, Any]]:
    """Build NaN-safe display rows mapping pre/post balance from SQLite ledger onto each prediction."""
    reserve_map: dict[int, float] = {}
    settle_map: dict[int, float] = {}
    if ledger is not None and not ledger.empty:
        for lrow in ledger.itertuples(index=False):
            if pd.isna(lrow.prediction_id):
                continue
            pid = int(lrow.prediction_id)
            m_type = str(lrow.movement_type)
            if m_type == "STAKE_RESERVE":
                reserve_map[pid] = float(lrow.balance_after_usd)
            elif m_type == "SETTLEMENT_PAYOUT":
                settle_map[pid] = float(lrow.balance_after_usd)

    rows_disp: list[dict[str, Any]] = []
    for r in view.itertuples(index=False):
        if pd.isna(r.prediction_id):
            continue
        pid = int(r.prediction_id)
        stake = float(r.stake_usd)
        pnl = None if pd.isna(r.net_pnl_usd) else float(r.net_pnl_usd)
        bal_after_res = reserve_map.get(pid)
        bal_before = (bal_after_res + stake) if bal_after_res is not None else None
        bal_after = settle_map.get(pid, bal_after_res)
        rows_disp.append({
            "Mã" if lang == "vi" else "Ticker": str(r.ticker),
            "Thời gian dự đoán" if lang == "vi" else "Prediction time": format_timestamp_display(
                r.entry_time_utc, tz_name=tz_name, date_format=date_fmt
            ),
            "Lựa chọn" if lang == "vi" else "Direction": str(r.direction),
            "Số dư trước" if lang == "vi" else "Balance before": (
                format_display_money(bal_before, base_currency="USD", display_currency=cur_code, fx=fx)
                if bal_before is not None
                else "—"
            ),
            "Giá thực tế" if lang == "vi" else "Settlement price": (
                f"{float(r.settlement_price):,.0f} đ" if pd.notna(r.settlement_price) else "—"
            ),
            "Kết quả" if lang == "vi" else "Result": str(r.status),
            "Cộng/Trừ" if lang == "vi" else "P&L": (
                format_display_money(pnl, base_currency="USD", display_currency=cur_code, fx=fx, signed=True)
                if pnl is not None
                else f"-{format_display_money(stake, base_currency='USD', display_currency=cur_code, fx=fx)}"
            ),
            "Số dư sau" if lang == "vi" else "Balance after": (
                format_display_money(bal_after, base_currency="USD", display_currency=cur_code, fx=fx)
                if bal_after is not None
                else "—"
            ),
        })
    return rows_disp


def _open_account_dialog(section: str, current_user: dict[str, Any], prefs: dict[str, str], auth_svc: AuthService) -> None:
    lang = prefs.get("language", "vi")
    cur_code = prefs.get("currency", "VND")
    tz_name = prefs.get("timezone", "Asia/Ho_Chi_Minh")
    date_fmt = prefs.get("date_format", "DD/MM/YYYY")
    fx = get_active_fx_rate(secrets_mapping=_safe_secrets())

    store = SimulatorStore(DEFAULT_SIMULATOR_DB)
    user_svc = UserAccountService(store)
    acct_svc = PaperAccountService(store)
    hist_repo = TradingHistoryRepository(store)
    sim_profile = user_svc.resolve_auth_user(current_user)
    sim_uid = str(sim_profile["user_id"])
    sim_acct = acct_svc.get_account(sim_uid)

    title_map = {
        "profile": "Hồ sơ cá nhân" if lang == "vi" else "Personal profile",
        "deposit": "Nạp vốn ảo mô phỏng" if lang == "vi" else "Virtual funds top-up",
        "deposit_history": "Lịch sử nạp tiền ảo" if lang == "vi" else "Virtual deposit history",
        "play_history": "Lịch sử chơi thử nghiệm" if lang == "vi" else "Prediction history",
        "security": "Bảo mật & Liên kết tài khoản" if lang == "vi" else "Security & Linked accounts",
    }

    @st.dialog(title_map.get(section, "Account"), width="large", on_dismiss=_dismiss_account_dialog)
    def _dialog():
        if section == "profile":
            c_av, c_info = st.columns([1, 3], vertical_alignment="center")
            with c_av:
                initials = escape(str(current_user.get("initials", "HA")))
                st.html(
                    f'<div style="width:68px;height:68px;border-radius:50%;background:linear-gradient(135deg,#F15A29,#14151A);'
                    f'color:#FFF;display:grid;place-items:center;font-size:1.35rem;font-weight:700;">{initials}</div>'
                )
            with c_info:
                st.markdown(f"**{current_user.get('full_name', '')}** (`@{current_user.get('username', '')}`)")
                st.caption(f"Email: `{current_user.get('email', '')}`")
                country_disp = COUNTRY_LABELS.get(lang, COUNTRY_LABELS["vi"]).get(prefs.get("country", "VN"), "VN")
                st.caption(
                    f"{'Quốc gia' if lang == 'vi' else 'Country'}: **{country_disp}** · "
                    f"{'Ngôn ngữ' if lang == 'vi' else 'Language'}: **{lang.upper()}** · "
                    f"{'Tiền tệ' if lang == 'vi' else 'Currency'}: **{cur_code}**"
                )
            st.divider()
            with st.form("dlg_edit_profile_form"):
                new_name = st.text_input(
                    "Tên hiển thị" if lang == "vi" else "Display name",
                    value=str(current_user.get("full_name", "")),
                )
                save_p = st.form_submit_button(
                    "Cập nhật hồ sơ" if lang == "vi" else "Update profile",
                    type="primary",
                    width="stretch",
                )
                if save_p:
                    try:
                        updated = auth_svc.update_profile(int(current_user["user_id"]), full_name=new_name)
                        st.session_state.auth_user = updated
                        st.session_state["acct_dialog_section"] = None
                        st.success("Đã cập nhật tên hồ sơ." if lang == "vi" else "Profile updated.")
                        st.rerun()
                    except AuthError as exc:
                        st.error(str(exc))

        elif section == "deposit":
            st.info(t("acct.virtual_notice", lang), icon=":material/account_balance_wallet:")
            bal_str = format_display_money(
                float(sim_acct["cash_balance_usd"]),
                base_currency="USD",
                display_currency=cur_code,
                fx=fx,
                include_base_ref=(cur_code != "USD"),
            )
            st.metric(
                "Số dư mô phỏng hiện tại" if lang == "vi" else "Current virtual balance",
                bal_str,
            )
            if fx.is_available and fx.rate:
                st.caption(f"FX: 1 USD = {fx.rate:,.0f} VND ({fx.source})")
            preset = st.segmented_control(
                "Mức nạp nhanh (USD ảo)" if lang == "vi" else "Quick presets (Virtual USD)",
                ["$1,000", "$5,000", "$10,000"],
                default="$5,000",
                selection_mode="single",
                key="dlg_topup_preset",
            )
            preset_val = float((preset or "$5,000").replace("$", "").replace(",", ""))
            with st.form("dlg_virtual_topup_form"):
                amt = st.number_input(
                    "Số tiền nạp mô phỏng (USD gốc)" if lang == "vi" else "Virtual top-up amount (Base USD)",
                    min_value=10.0,
                    max_value=100_000.0,
                    value=preset_val,
                    step=100.0,
                )
                note = st.text_input(
                    "Ghi chú" if lang == "vi" else "Note",
                    value="Nạp vốn ảo thử nghiệm" if lang == "vi" else "Virtual top-up",
                )
                ok_dep = st.form_submit_button(
                    "Cấp thêm vốn ảo" if lang == "vi" else "Add virtual capital",
                    type="primary",
                    width="stretch",
                )
                if ok_dep:
                    try:
                        acct_svc.top_up_virtual_capital(sim_uid, amt, note=note)
                        st.success(
                            f"+${amt:,.2f} USD ảo đã được cộng vào tài khoản."
                            if lang == "vi"
                            else f"+${amt:,.2f} virtual USD added to your account."
                        )
                        st.session_state["acct_dialog_section"] = None
                        st.rerun()
                    except SimulatorError as exc:
                        st.error(str(exc))

        elif section == "deposit_history":
            ledger = hist_repo.list_cash_ledger(sim_uid, limit=200)
            dep_df = ledger[ledger["movement_type"].isin(["INITIAL_GRANT", "VIRTUAL_TOPUP"])].copy()
            if dep_df.empty:
                st.caption("Chưa có giao dịch nạp vốn nào." if lang == "vi" else "No virtual deposit entries yet.")
            else:
                out_rows = []
                for r in dep_df.itertuples(index=False):
                    amt_usd = float(r.amount_usd)
                    disp_amt = (
                        convert_amount(amt_usd, from_currency="USD", to_currency=cur_code, rate_usd_vnd=fx.rate)
                        if fx.is_available and fx.rate
                        else amt_usd
                    )
                    out_rows.append({
                        "Mã GD" if lang == "vi" else "TX ID": f"SIM-{int(r.ledger_id):05d}",
                        "Thời gian" if lang == "vi" else "Time": format_timestamp_display(r.created_at_utc, tz_name=tz_name, date_format=date_fmt),
                        f"{'Số tiền' if lang == 'vi' else 'Amount'} ({cur_code})": round(disp_amt, 2 if cur_code == "USD" else 0),
                        "Tiền gốc (USD)" if lang == "vi" else "Base (USD)": round(amt_usd, 2),
                        "Trạng thái" if lang == "vi" else "Status": "Hoàn tất" if lang == "vi" else "Completed",
                        "Loại nạp" if lang == "vi" else "Type": "Tiền mô phỏng" if lang == "vi" else "Simulated Funds",
                    })
                st.dataframe(
                    pd.DataFrame(out_rows),
                    hide_index=True,
                    width="stretch",
                    alt="Lịch sử giao dịch nạp vốn ảo mô phỏng của tài khoản" if lang == "vi" else "Virtual funds top-up history",
                )

        elif section == "play_history":
            hist = hist_repo.list_user_predictions(sim_uid, limit=300)
            ledger = hist_repo.list_cash_ledger(sim_uid, limit=600)
            st.caption(
                f"{'Tài khoản đang lưu riêng' if lang == 'vi' else 'Isolated local account'}: "
                f"**{current_user.get('full_name', '')}** (`{sim_uid}`) · `data/prediction_simulator.db`"
            )
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Số dư hiện tại" if lang == "vi" else "Balance", format_display_money(float(sim_acct["cash_balance_usd"]), base_currency="USD", display_currency=cur_code, fx=fx))
            m2.metric("Thắng / Thua / Hòa" if lang == "vi" else "W / L / D", f"{int(sim_acct['wins'])} / {int(sim_acct['losses'])} / {int(sim_acct['draws'])}")
            m3.metric("Tỷ lệ thắng" if lang == "vi" else "Win Rate", f"{float(sim_acct['win_rate_pct']):.1f}%")
            m4.metric("Lãi / Lỗ ròng" if lang == "vi" else "Net P&L", format_display_money(float(sim_acct["net_pnl_usd"]), base_currency="USD", display_currency=cur_code, fx=fx, signed=True))

            if hist.empty:
                st.caption("Chưa có lượt dự đoán mô phỏng nào." if lang == "vi" else "No simulation predictions yet.")
            else:
                f1, f2 = st.columns(2)
                all_opt = "Tất cả" if lang == "vi" else "All"
                tickers = [all_opt] + sorted(hist["ticker"].astype(str).unique().tolist())
                sym_f = f1.selectbox("Lọc mã cổ phiếu" if lang == "vi" else "Filter ticker", tickers, key=f"dlg_hist_sym_{lang}")
                days_opts = (
                    ["Tất cả", "7 ngày gần nhất", "30 ngày gần nhất"]
                    if lang == "vi"
                    else ["All", "Last 7 days", "Last 30 days"]
                )
                days_f = f2.selectbox(
                    "Khoảng thời gian" if lang == "vi" else "Date filter",
                    days_opts,
                    key=f"dlg_hist_days_{lang}",
                )
                view = hist.copy()
                if sym_f != all_opt:
                    view = view[view["ticker"].astype(str).eq(sym_f)]
                if days_f != all_opt:
                    n_d = 7 if "7" in days_f else 30
                    ts_col = pd.to_datetime(view["entry_time_utc"], errors="coerce", utc=True)
                    cutoff = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=n_d)
                    view = view[ts_col >= cutoff]

                rows_disp = build_play_history_display_rows(
                    view,
                    ledger,
                    lang=lang,
                    cur_code=cur_code,
                    tz_name=tz_name,
                    date_fmt=date_fmt,
                    fx=fx,
                )
                if not rows_disp:
                    st.caption("Không có giao dịch nào khớp bộ lọc đã chọn." if lang == "vi" else "No predictions match the selected filter.")
                else:
                    st.dataframe(
                        pd.DataFrame(rows_disp),
                        hide_index=True,
                        width="stretch",
                        alt="Lịch sử dự đoán thử nghiệm kèm số dư trước và sau giao dịch" if lang == "vi" else "Prediction play history with balances",
                    )

        elif section == "security":
            sec_info = auth_svc.get_security_overview(int(current_user["user_id"]))
            st.markdown(
                f"- **{'Phương thức chính' if lang == 'vi' else 'Primary sign-in'}:** `{sec_info['primary_provider']}`\n"
                f"- **{'Mật khẩu cục bộ' if lang == 'vi' else 'Local password'}:** "
                f"{('Đã thiết lập' if lang == 'vi' else 'Configured') if sec_info['has_password'] else ('Chưa thiết lập' if lang == 'vi' else 'Not set')}\n"
                f"- **{'Xác minh email' if lang == 'vi' else 'Email verified'}:** "
                f"{('Đã xác minh' if lang == 'vi' else 'Verified') if sec_info['email_verified'] else ('Chưa xác minh' if lang == 'vi' else 'Unverified')}\n"
                f"- **{'Phiên đang hoạt động' if lang == 'vi' else 'Active sessions'}:** `{sec_info['active_sessions']}`"
            )
            st.divider()
            st.markdown(f"**{'Liên kết Google OAuth 2.0' if lang == 'vi' else 'Google Account Linking'}**")
            linked_map = {item["provider"]: item for item in sec_info["linked_providers"]}
            google_cfg = get_oauth_config("google", _safe_secrets())
            if "google" in linked_map:
                g_item = linked_map["google"]
                st.success(
                    f"{'Đã kết nối Google' if lang == 'vi' else 'Connected Google'} ({g_item.get('provider_email', '')})"
                )
                if st.button("Ngắt kết nối Google" if lang == "vi" else "Unlink Google", key="dlg_unlink_google"):
                    try:
                        auth_svc.unlink_oauth_provider(int(current_user["user_id"]), "google")
                        st.success("Đã ngắt liên kết Google." if lang == "vi" else "Google account unlinked.")
                        st.rerun()
                    except AuthError as exc:
                        st.error(str(exc))
            else:
                if google_cfg is not None:
                    link_state = auth_svc.issue_oauth_state(action="link", user_id=int(current_user["user_id"]))
                    link_url = build_oauth_authorize_url("google", link_state, google_cfg)
                    st.link_button(
                        "Kết nối tài khoản Google" if lang == "vi" else "Connect Google account",
                        link_url,
                        icon=":material/link:",
                        type="primary",
                    )
                else:
                    st.caption(
                        "Chưa cấu hình Google OAuth credentials để kết nối."
                        if lang == "vi"
                        else "Google OAuth credentials are not configured yet."
                    )

            st.divider()
            st.markdown(f"**{'Đổi mật khẩu' if lang == 'vi' else 'Change Password'}**")
            with st.form("dlg_change_pw_form"):
                cur_pw = ""
                if sec_info["has_password"]:
                    cur_pw = st.text_input("Mật khẩu hiện tại" if lang == "vi" else "Current password", type="password")
                new_pw = st.text_input("Mật khẩu mới (tối thiểu 8 ký tự)" if lang == "vi" else "New password (min 8 chars)", type="password")
                conf_pw = st.text_input("Nhập lại mật khẩu mới" if lang == "vi" else "Confirm new password", type="password")
                pw_ok = st.form_submit_button("Lưu mật khẩu mới" if lang == "vi" else "Save new password", width="stretch")
                if pw_ok:
                    if new_pw != conf_pw:
                        st.error("Mật khẩu nhập lại không khớp." if lang == "vi" else "Passwords do not match.")
                    else:
                        try:
                            auth_svc.change_password(int(current_user["user_id"]), cur_pw, new_pw)
                            st.success("Đã cập nhật mật khẩu thành công." if lang == "vi" else "Password updated successfully.")
                        except AuthError as exc:
                            st.error(str(exc))

            st.divider()
            c_s1, c_s2 = st.columns(2)
            if c_s1.button("Đăng xuất khỏi các phiên khác" if lang == "vi" else "Sign out other sessions", width="stretch", key="dlg_revoke_other"):
                revoked = auth_svc.revoke_other_sessions(
                    int(current_user["user_id"]),
                    str(st.session_state.get("auth_session_token", "")),
                )
                st.success(f"Đã thu hồi {revoked} phiên khác." if lang == "vi" else f"Revoked {revoked} other sessions.")
            if c_s2.button("Đăng xuất phiên hiện tại" if lang == "vi" else "Sign out", type="secondary", width="stretch", key="dlg_signout_now"):
                auth_svc.revoke_session(str(st.session_state.get("auth_session_token", "")))
                st.session_state.auth_user = None
                st.session_state.auth_session_token = ""
                st.session_state["acct_dialog_section"] = None
                st.rerun()

    _dialog()


def render_account_header_widget(
    current_user: dict[str, Any],
    prefs: dict[str, str],
    auth_svc: AuthService,
) -> None:
    """Compact header account widget (avatar, name, dropdown menu with 7 actions)."""
    lang = prefs.get("language", "vi")
    cur_code = prefs.get("currency", "VND")
    initials = str(current_user.get("initials", "HA"))
    full_name = str(current_user.get("full_name", "Trader"))

    pop_ver = int(st.session_state.get("_acct_pop_ver", 0))
    pop_label = f"{initials} · {full_name} ({cur_code})"

    def _trigger_dialog(section_name: str) -> None:
        st.session_state["acct_dialog_section"] = section_name
        st.session_state["_acct_pop_ver"] = pop_ver + 1
        st.rerun()

    with st.popover(
        pop_label,
        icon=":material/account_circle:",
        width="stretch",
        key=f"acct_menu_popover_{pop_ver}",
    ):
        st.caption(f"{current_user.get('email', '')} · {prefs.get('country', 'VN')} · {lang.upper()}")
        if st.button(t("acct.profile", lang), icon=":material/person:", width="stretch", key=f"acct_menu_profile_{pop_ver}"):
            _trigger_dialog("profile")
        if st.button(t("acct.deposit", lang), icon=":material/add_card:", width="stretch", key=f"acct_menu_deposit_{pop_ver}"):
            _trigger_dialog("deposit")
        if st.button(t("acct.deposit_history", lang), icon=":material/receipt_long:", width="stretch", key=f"acct_menu_dep_hist_{pop_ver}"):
            _trigger_dialog("deposit_history")
        if st.button(t("acct.play_history", lang), icon=":material/history:", width="stretch", key=f"acct_menu_play_hist_{pop_ver}"):
            _trigger_dialog("play_history")
        if st.button(t("acct.settings", lang), icon=":material/settings:", width="stretch", key=f"acct_menu_settings_{pop_ver}"):
            st.session_state["acct_dialog_section"] = None
            st.session_state["_acct_pop_ver"] = pop_ver + 1
            st.session_state.hose_nav = "Settings"
            st.rerun()
        if st.button(t("acct.security", lang), icon=":material/shield:", width="stretch", key=f"acct_menu_security_{pop_ver}"):
            _trigger_dialog("security")
        if st.button(t("acct.logout", lang), icon=":material/logout:", width="stretch", key=f"acct_menu_logout_{pop_ver}"):
            auth_svc.revoke_session(str(st.session_state.get("auth_session_token", "")))
            st.session_state["acct_dialog_section"] = None
            st.session_state["_acct_pop_ver"] = pop_ver + 1
            st.session_state.auth_user = None
            st.session_state.auth_session_token = ""
            st.rerun()

    active_section = st.session_state.get("acct_dialog_section")
    if active_section in {"profile", "deposit", "deposit_history", "play_history", "security"}:
        _open_account_dialog(str(active_section), current_user, prefs, auth_svc)
