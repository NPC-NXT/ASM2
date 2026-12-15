from __future__ import annotations

import streamlit as st

from src.currency import (
    FXRateError,
    get_active_fx_rate,
    refresh_fx_rate_from_public_api,
    save_fx_rate,
)
from src.dashboard_ui import render_kpi_grid, render_page_header, render_section_heading
from src.i18n import COUNTRY_LABELS, t
from src.preferences import (
    PreferencesService,
    SUPPORTED_COUNTRIES,
    SUPPORTED_CURRENCIES,
    SUPPORTED_DATE_FORMATS,
    SUPPORTED_LANGUAGES,
    SUPPORTED_THEMES,
    SUPPORTED_TIMEZONES,
    format_timestamp_display,
)


def _safe_secrets():
    try:
        return st.secrets
    except Exception:
        return None


@st.cache_resource
def _get_settings_prefs_svc(_ver: int = 2) -> PreferencesService:
    _ = _ver
    return PreferencesService()


prefs_svc = _get_settings_prefs_svc(2)
auth_user = st.session_state.get("auth_user")
u_key = prefs_svc.user_key(auth_user)
cfg = prefs_svc.load(u_key)
st.session_state["user_prefs"] = cfg

lang = cfg["language"]
fx = get_active_fx_rate(secrets_mapping=_safe_secrets())

render_page_header(
    t("set.kicker", lang),
    t("set.title", lang),
    t("set.sub", lang),
)

country_names = COUNTRY_LABELS.get(lang, COUNTRY_LABELS["vi"])

render_kpi_grid([
    {
        "icon": "sparkles",
        "label": t("set.lang_sec", lang),
        "value": "Tiếng Việt" if cfg["language"] == "vi" else "English",
        "caption": "Đồng bộ menu, biểu đồ & đăng nhập" if lang == "vi" else "Synced across UI & auth",
    },
    {
        "icon": "layers",
        "label": t("set.country_sec", lang),
        "value": country_names.get(cfg["country"], cfg["country"]),
        "caption": "Thiết lập độc lập (không suy từ IP)" if lang == "vi" else "User-selected region",
    },
    {
        "icon": "wallet",
        "label": t("set.currency_sec", lang),
        "value": f"{cfg['currency']} ({'₫' if cfg['currency'] == 'VND' else '$'})",
        "delta": (f"1 USD = {fx.rate:,.0f} VND" if lang == "en" else f"1 USD = {fx.rate:,.0f} đ") if fx.is_available and fx.rate else ("No FX rate" if lang == "en" else "Chưa có tỷ giá"),
        "delta_tone": "pos" if fx.is_available else "neg",
        "caption": fx.source,
        "variant": "mint",
    },
    {
        "icon": "calendar",
        "label": t("set.tz_sec", lang),
        "value": cfg["date_format"],
        "caption": cfg["timezone"],
    },
])

left_col, right_col = st.columns([1.4, 1.0], gap="large")

with left_col:
    with st.container(border=True):
        render_section_heading(
            "Quản lý cá nhân & Khu vực sử dụng" if lang == "vi" else "Account Regional Preferences",
            (
                (f"Saved for account '{auth_user['full_name']}' (persisted across sign-ins)." if lang == "en" else f"Lưu riêng cho tài khoản `{auth_user['full_name']}` (giữ nguyên qua các lần đăng nhập).")
                if auth_user
                else ("Saved for local workspace session." if lang == "en" else "Lưu cấu hình cho phiên cục bộ.")
            ),
        )
        with st.form("user_preferences_form"):
            r1_c1, r1_c2 = st.columns(2)
            sel_lang = r1_c1.selectbox(
                t("set.lang_sec", lang),
                list(SUPPORTED_LANGUAGES),
                format_func=lambda x: "Tiếng Việt" if x == "vi" else "English",
                index=list(SUPPORTED_LANGUAGES).index(cfg["language"]),
            )
            sel_country = r1_c2.selectbox(
                t("set.country_sec", lang),
                list(SUPPORTED_COUNTRIES),
                format_func=lambda x: country_names.get(x, x),
                index=list(SUPPORTED_COUNTRIES).index(cfg["country"]),
            )

            r2_c1, r2_c2 = st.columns(2)
            sel_currency = r2_c1.selectbox(
                t("set.currency_sec", lang),
                list(SUPPORTED_CURRENCIES),
                format_func=lambda x: "VND (₫)" if x == "VND" else "USD ($)",
                index=list(SUPPORTED_CURRENCIES).index(cfg["currency"]),
            )
            sel_dfmt = r2_c2.selectbox(
                "Định dạng ngày tháng" if lang == "vi" else "Date format",
                list(SUPPORTED_DATE_FORMATS),
                index=list(SUPPORTED_DATE_FORMATS).index(cfg["date_format"]),
            )

            r3_c1, r3_c2 = st.columns(2)
            sel_tz = r3_c1.selectbox(
                "Múi giờ hiển thị" if lang == "vi" else "Display timezone",
                list(SUPPORTED_TIMEZONES),
                index=list(SUPPORTED_TIMEZONES).index(cfg["timezone"]),
            )
            sel_theme = r3_c2.selectbox(
                "Giao diện hiển thị (Sáng / Tối)" if lang == "vi" else "Workspace appearance (Light / Dark)",
                list(SUPPORTED_THEMES),
                format_func=lambda x: (
                    ("Sáng · Nền trắng ban ngày" if x == "light" else "Tối · Nền đen ban đêm")
                    if lang == "vi"
                    else ("Light · Bright daytime" if x == "light" else "Dark · Night comfort")
                ),
                index=list(SUPPORTED_THEMES).index(cfg.get("theme", "light")),
            )

            submitted = st.form_submit_button(
                t("set.save_btn", lang),
                icon=":material/save:",
                type="primary",
                width="stretch",
            )
            if submitted:
                saved = prefs_svc.save(
                    {
                        "language": sel_lang,
                        "country": sel_country,
                        "currency": sel_currency,
                        "date_format": sel_dfmt,
                        "timezone": sel_tz,
                        "theme": sel_theme,
                    },
                    user_key=u_key,
                )
                st.session_state["user_prefs"] = saved
                st.session_state["workspace_theme"] = saved["theme"]
                st.session_state["auth_language"] = saved["language"]
                st.success(t("set.saved_ok", saved["language"]))
                st.rerun()

with right_col:
    with st.container(border=True):
        render_section_heading(
            "Tỷ giá chuyển đổi & Quy tắc minh bạch" if lang == "vi" else "FX Rate & Transparency Rules",
            (
                "Monetary values are converted from their base currency on display instead of swapping symbols blindly."
                if lang == "en"
                else "Không chỉ đổi ký hiệu; mọi giá trị tiền tệ được quy đổi từ đơn vị gốc khi hiển thị."
            ),
        )
        if fx.is_available and fx.rate:
            upd_str = format_timestamp_display(fx.updated_at_utc, tz_name=cfg["timezone"], date_format=cfg["date_format"])
            st.success(f"**1 USD = {fx.rate:,.0f} VND** · {fx.source} · `{upd_str}`", icon=":material/currency_exchange:")
        else:
            st.error("Hiện chưa có tỷ giá USD/VND hợp lệ; hệ thống không tự tạo tỷ giá giả.", icon=":material/error:")

        if st.button("Cập nhật tỷ giá USD/VND trực tuyến" if lang == "vi" else "Refresh live USD/VND FX rate", icon=":material/sync:", width="stretch", key="refresh_fx_btn"):
            try:
                new_fx = refresh_fx_rate_from_public_api()
                st.success(f"Đã cập nhật tỷ giá: 1 USD = {new_fx.rate:,.0f} VND ({new_fx.source}).")
                st.rerun()
            except FXRateError as exc:
                st.warning(str(exc))

        with st.expander("Cấu hình tỷ giá tham chiếu thủ công" if lang == "vi" else "Manual reference FX rate"):
            with st.form("manual_fx_form"):
                manual_rate = st.number_input(
                    "Tỷ giá USD/VND" if lang == "vi" else "USD to VND rate",
                    min_value=15_000.0,
                    max_value=40_000.0,
                    value=float(fx.rate or 25_450.0),
                    step=50.0,
                )
                ok_fx = st.form_submit_button("Áp dụng tỷ giá" if lang == "vi" else "Apply FX rate", width="stretch")
                if ok_fx:
                    save_fx_rate(manual_rate, source="Tỷ giá cấu hình bởi người dùng")
                    st.success("Đã lưu tỷ giá USD/VND mới.")
                    st.rerun()

        st.info(
            "- Quốc gia, ngôn ngữ, múi giờ và tiền tệ là **4 thiết lập độc lập**.\n"
            "- Timestamp gốc trong SQLite luôn giữ UTC; chỉ đổi định dạng khi hiển thị.\n"
            "- Giá cổ phiếu sàn HOSE gốc dùng VND; nếu hiển thị USD chỉ là giá trị quy đổi tham khảo."
            if lang == "vi"
            else "- Country, language, timezone, and currency are **independent settings**.\n"
            "- Database timestamps stay in UTC; timezone only formats presentation.\n"
            "- HOSE stock prices are natively VND; any USD figure is a reference conversion.",
            icon=":material/shield:",
        )
