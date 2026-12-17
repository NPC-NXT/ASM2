from __future__ import annotations

from html import escape
from pathlib import Path
import time
from typing import Any
import streamlit as st

from src.account_views import render_account_header_widget
from src.ai.chat_bubble import render_floating_ai_bubble
from src.auth import (
    AuthError,
    AuthService,
    OAUTH_PROVIDERS,
    build_oauth_authorize_url,
    exchange_oauth_code,
    get_oauth_config,
)
from src.auth_ui import render_liquid_auth
from src.dashboard_ui import apply_dashboard_style, render_top_bar
from src.data.cache import start_background_prewarm
from src.i18n import t
from src.preferences import PreferencesService

st.set_page_config(
    page_title="HOSE Analytics · Research Workspace",
    page_icon=":material/monitoring:",
    layout="wide",
    initial_sidebar_state="expanded",
)
start_background_prewarm()

ROOT = Path(__file__).parent
_COMPILED_PAGE_CACHE: dict[tuple[str, int], Any] = {}


def _run_page_fast(path: Path) -> None:
    """Execute a page script using mtime-cached compiled bytecode (skips re-reading & parsing on switches)."""
    resolved = path.resolve()
    mtime_ns = resolved.stat().st_mtime_ns
    cache_key = (str(resolved), mtime_ns)
    code_obj = _COMPILED_PAGE_CACHE.get(cache_key)
    if code_obj is None:
        source_text = resolved.read_text(encoding="utf-8")
        code_obj = compile(source_text, str(resolved), "exec")
        # Evict stale versions of this same file
        for old_k in [k for k in _COMPILED_PAGE_CACHE if k[0] == str(resolved)]:
            _COMPILED_PAGE_CACHE.pop(old_k, None)
        _COMPILED_PAGE_CACHE[cache_key] = code_obj
    exec(code_obj, {"__name__": "__main__", "__file__": str(resolved)})

# (page_path, breadcrumb_group, material_icon, tooltip)
NAV: dict[str, tuple[str, str, str, str]] = {
    "Tổng quan": ("pages/01_Tong_quan.py", "Workspace", ":material/grid_view:", "Tổng quan thị trường HOSE"),
    "Tra cứu mã": ("pages/06_Du_bao.py", "Records", ":material/candlestick_chart:", "Tra cứu mã & bảng giá HOSE"),
    "Dữ liệu": ("pages/02_Quan_ly_du_lieu.py", "Records", ":material/database:", "Quản lý dữ liệu OHLCV"),
    "Chất lượng dữ liệu": ("pages/03_Chat_luong_du_lieu.py", "Records", ":material/verified_user:", "Kiểm định chất lượng dữ liệu"),
    "Analytics": ("pages/04_Phan_tich_du_lieu.py", "Intelligence", ":material/monitoring:", "Phân tích dữ liệu khám phá"),
    "Phân cụm": ("pages/05_Machine_Learning.py", "Intelligence", ":material/hub:", "Phân cụm doanh nghiệp (ML)"),
    "Mô hình & Giao dịch": ("pages/07_Mo_hinh.py", "Execution", ":material/account_balance_wallet:", "Mô hình dự báo & Giao dịch giả lập"),
    "Stock Prediction Simulator": ("pages/09_Stock_Prediction_Simulator.py", "Execution", ":material/sports_esports:", "Stock Prediction Simulator · Tiền ảo theo giá thị trường"),
    "HOSE AI Assistant": ("pages/10_HOSE_AI_Assistant.py", "Intelligence", ":material/smart_toy:", "HOSE AI Assistant · Trợ lý phân tích dữ liệu HOSE"),
    "Settings": ("pages/08_Settings.py", "System", ":material/settings:", "Cài đặt hệ thống"),
}

PRIMARY_RAIL = [
    "Tổng quan",
    "Tra cứu mã",
    "Analytics",
    "Phân cụm",
    "Mô hình & Giao dịch",
    "Stock Prediction Simulator",
    "HOSE AI Assistant",
]
SECONDARY_RAIL = [
    "Dữ liệu",
    "Chất lượng dữ liệu",
    "Settings",
]

if "hose_nav" not in st.session_state or st.session_state.hose_nav not in NAV:
    st.session_state.hose_nav = "Tổng quan"

if "global_horizon" not in st.session_state:
    st.session_state.global_horizon = "1 năm"

st.session_state.setdefault("auth_user", None)
st.session_state.setdefault("auth_session_token", "")
st.session_state.setdefault("auth_mode", "login")
st.session_state.setdefault("auth_error", "")
st.session_state.setdefault("auth_notice", "")
st.session_state.setdefault("_last_auth_nonce", None)
st.session_state.setdefault("oauth_csrf_state", "")

@st.cache_resource
def _get_prefs_service(_schema_ver: int = 2) -> PreferencesService:
    _ = _schema_ver
    return PreferencesService()


@st.cache_resource
def _get_auth_service(_schema_ver: int = 2) -> AuthService:
    _ = _schema_ver
    return AuthService()


prefs_svc = _get_prefs_service(2)
if "auth_language" not in st.session_state:
    st.session_state.auth_language = prefs_svc.load("guest_local").get("language", "vi")


def _safe_secrets():
    try:
        return st.secrets
    except Exception:
        return None


auth_service = _get_auth_service(2)

# Handle OAuth callback when an already signed-in user connects Google ("action == 'link'")
qp_code_top = st.query_params.get("code")
qp_state_top = st.query_params.get("state")
if st.session_state.auth_user and qp_code_top and qp_state_top and ":" in str(qp_state_top):
    prov_top, tok_top = str(qp_state_top).split(":", 1)
    try:
        state_info = auth_service.consume_oauth_state_info(tok_top)
        if (
            state_info is None
            or state_info["action"] != "link"
            or state_info["link_user_id"] != int(st.session_state.auth_user["user_id"])
            or prov_top not in OAUTH_PROVIDERS
        ):
            raise AuthError("Phiên liên kết tài khoản không hợp lệ hoặc đã hết hạn.")
        cfg_top = get_oauth_config(prov_top, _safe_secrets())
        if cfg_top is None:
            raise AuthError("Thiếu cấu hình OAuth.")
        prof_top = exchange_oauth_code(prov_top, str(qp_code_top), cfg_top)
        st.session_state.auth_user = auth_service.link_oauth_provider(
            int(st.session_state.auth_user["user_id"]),
            provider=prof_top["provider"],
            provider_user_id=prof_top["provider_user_id"],
            provider_email=prof_top["email"],
        )
        st.query_params.clear()
        st.session_state["oauth_link_notice"] = f"Đã kết nối thành công {OAUTH_PROVIDERS[prov_top]['label']}."
        st.rerun()
    except AuthError as exc:
        st.query_params.clear()
        st.session_state["oauth_link_error"] = str(exc)
        st.rerun()

# Enforce server-side session revocation ("Sign out other sessions") — checked every 30s to keep switches instant
if st.session_state.auth_user and st.session_state.get("auth_session_token"):
    _now_mono = time.monotonic()
    _last_chk = float(st.session_state.get("_session_checked_at", 0.0))
    if (_now_mono - _last_chk) >= 30.0:
        if not auth_service.is_session_valid(str(st.session_state.auth_session_token)):
            st.session_state.auth_user = None
            st.session_state.auth_session_token = ""
            st.session_state.auth_error = "Phiên đăng nhập đã được thu hồi từ thiết bị khác."
            st.rerun()
        st.session_state["_session_checked_at"] = _now_mono


# ==============================================================================
# AUTHENTICATION GATE (Bilingual Christmas × Sunset-Coral Liquid Login)
# ==============================================================================
if not st.session_state.auth_user:
    # Handle OAuth cancellation/error callback (?error=...&error_description=...)
    qp_error = st.query_params.get("error")
    if qp_error:
        desc = st.query_params.get("error_description") or qp_error
        st.query_params.clear()
        st.session_state.auth_error = f"OAuth cancelled or failed: {desc}" if st.session_state.auth_language == "en" else f"Đăng nhập OAuth bị hủy hoặc không thành công: {desc}"
        st.session_state.auth_mode = "login"
        st.rerun()

    # Handle incoming OAuth 2.0 callback (?code=...&state=<provider>:<token>)
    qp_code = st.query_params.get("code")
    qp_state = st.query_params.get("state")
    if qp_code and qp_state and ":" in str(qp_state):
        prov, token = str(qp_state).split(":", 1)
        try:
            state_info = auth_service.consume_oauth_state_info(token)
            if prov not in OAUTH_PROVIDERS or state_info is None or state_info["action"] != "login":
                raise AuthError(
                    "Invalid or expired OAuth state. Please try again."
                    if st.session_state.auth_language == "en"
                    else "Phiên xác thực OAuth không hợp lệ hoặc đã hết hạn. Vui lòng thử lại."
                )
            cfg = get_oauth_config(prov, _safe_secrets())
            if cfg is None:
                raise AuthError(f"Missing OAuth config for {OAUTH_PROVIDERS[prov]['label']}.")
            profile = exchange_oauth_code(prov, str(qp_code), cfg)
            user = auth_service.upsert_oauth_user(
                provider=profile["provider"],
                provider_user_id=profile["provider_user_id"],
                full_name=profile["full_name"],
                email=profile["email"],
                email_verified=bool(profile.get("email_verified", False)),
            )
            st.query_params.clear()
            st.session_state.auth_user = user
            st.session_state.auth_session_token = auth_service.create_session(user["user_id"])
            st.session_state.auth_error = ""
            st.session_state.auth_notice = ""
            st.session_state.oauth_csrf_state = ""
            st.rerun()
        except AuthError as exc:
            st.query_params.clear()
            st.session_state.auth_error = str(exc)
            st.session_state.auth_mode = "login"
            st.session_state.oauth_csrf_state = ""
            st.rerun()

    # Completely remove Streamlit's hazy Deploy header bar & outer margins on the login screen
    st.html("""
    <style>
      header[data-testid="stHeader"],
      [data-testid="stHeader"],
      [data-testid="stToolbar"],
      [data-testid="stDecoration"],
      [data-testid="stStatusWidget"],
      #MainMenu,
      [data-testid="stSidebar"],
      [data-testid="stSidebarCollapsedControl"] {
        display: none !important;
        height: 0 !important;
        visibility: hidden !important;
      }
      [data-testid="stAppViewContainer"],
      [data-testid="stMain"],
      [data-testid="stMain"] .block-container {
        padding: 0 !important;
        margin: 0 !important;
        max-width: 100% !important;
        background: #E64D22 !important;
      }
      [data-testid="stMain"] [data-testid="stVerticalBlock"] {
        gap: 0 !important;
      }
    </style>
    """)

    # Build real OAuth 2.0 URLs for any configured provider (Google, Facebook, Discord)
    oauth_urls: dict[str, str] = {}
    sec = _safe_secrets()
    configured_providers = [
        (prov_key, cfg)
        for prov_key in ("google", "facebook", "discord")
        if (cfg := get_oauth_config(prov_key, sec)) is not None
    ]
    if configured_providers:
        if not st.session_state.get("oauth_csrf_state"):
            st.session_state.oauth_csrf_state = auth_service.issue_oauth_state()
        for prov_key, cfg in configured_providers:
            oauth_urls[prov_key] = build_oauth_authorize_url(
                prov_key,
                st.session_state.oauth_csrf_state,
                cfg,
            )

    auth_result = render_liquid_auth(
        mode=st.session_state.auth_mode,
        error=st.session_state.auth_error,
        notice=st.session_state.auth_notice,
        language=st.session_state.auth_language,
        oauth_urls=oauth_urls,
        key="hose_auth_screen",
    )

    action = getattr(auth_result, "action", None)
    if isinstance(action, dict):
        nonce = action.get("nonce")
        if nonce is None or nonce != st.session_state._last_auth_nonce:
            st.session_state._last_auth_nonce = nonce
            act_type = action.get("type")
            try:
                if act_type == "set_language":
                    new_lang = "en" if str(action.get("language")) == "en" else "vi"
                    st.session_state.auth_language = new_lang
                    guest_p = prefs_svc.load("guest_local")
                    guest_p["language"] = new_lang
                    prefs_svc.save(guest_p, "guest_local")
                    st.rerun()
                elif act_type == "login":
                    user = auth_service.authenticate(
                        str(action.get("username", "")),
                        str(action.get("password", "")),
                    )
                    st.session_state.auth_user = user
                    st.session_state.auth_session_token = auth_service.create_session(user["user_id"])
                    st.session_state.auth_error = ""
                    st.session_state.auth_notice = ""
                    st.session_state.auth_mode = "login"
                    st.rerun()
                elif act_type == "register":
                    user = auth_service.register(
                        str(action.get("full_name", "")),
                        str(action.get("email", "")),
                        str(action.get("password", "")),
                    )
                    st.session_state.auth_user = user
                    st.session_state.auth_session_token = auth_service.create_session(user["user_id"])
                    # Inherit user's pre-login chosen language on fresh registration
                    prefs_svc.save(
                        {**prefs_svc.load(prefs_svc.user_key(user)), "language": st.session_state.auth_language},
                        prefs_svc.user_key(user),
                    )
                    st.session_state.auth_error = ""
                    st.session_state.auth_notice = ""
                    st.session_state.auth_mode = "login"
                    st.rerun()
                elif act_type == "forgot_request":
                    res = auth_service.request_password_reset(str(action.get("email", "")))
                    st.session_state.auth_error = ""
                    st.session_state.auth_notice = str(res["message"])
                    st.rerun()
                elif act_type == "forgot_confirm":
                    auth_service.confirm_password_reset(
                        str(action.get("email", "")),
                        str(action.get("code", "")),
                        str(action.get("new_password", "")),
                    )
                    st.session_state.auth_error = ""
                    st.session_state.auth_notice = (
                        "Password reset successful. Please sign in."
                        if st.session_state.auth_language == "en"
                        else "Đặt lại mật khẩu thành công. Vui lòng đăng nhập."
                    )
                    st.rerun()
            except AuthError as exc:
                st.session_state.auth_notice = ""
                st.session_state.auth_error = str(exc)
                st.session_state.auth_mode = "register" if act_type == "register" else "login"
                st.rerun()

    st.stop()

# ==============================================================================
# AUTHENTICATED WORKSPACE (Slim 78px Icon-Only Rail + Custom Account Header)
# ==============================================================================
current_user = st.session_state.auth_user
u_prefs_key = prefs_svc.user_key(current_user)
if st.session_state.get("_prefs_loaded_for") != u_prefs_key or "user_prefs" not in st.session_state:
    user_prefs = prefs_svc.load(u_prefs_key)
    st.session_state["user_prefs"] = user_prefs
    st.session_state["workspace_theme"] = "dark" if str(user_prefs.get("theme", "light")).lower() == "dark" else "light"
    st.session_state["_prefs_loaded_for"] = u_prefs_key
else:
    user_prefs = dict(st.session_state["user_prefs"])
    if "workspace_theme" not in st.session_state:
        st.session_state["workspace_theme"] = "dark" if str(user_prefs.get("theme", "light")).lower() == "dark" else "light"
    user_prefs["theme"] = st.session_state["workspace_theme"]
    st.session_state["user_prefs"] = user_prefs

active_lang = user_prefs.get("language", "vi")
active_theme = st.session_state["workspace_theme"]
st.session_state.auth_language = active_lang
apply_dashboard_style(theme=active_theme)


def _select_nav_page(target_label: str) -> None:
    st.session_state["acct_dialog_section"] = None
    st.session_state.hose_nav = target_label


def _toggle_workspace_theme() -> None:
    cur = st.session_state.get("workspace_theme", "light")
    nxt = "light" if cur == "dark" else "dark"
    st.session_state["workspace_theme"] = nxt
    base_prefs = dict(st.session_state.get("user_prefs") or {})
    base_prefs["theme"] = nxt
    try:
        saved = prefs_svc.save(base_prefs, user_key=u_prefs_key)
        saved["theme"] = nxt
        st.session_state["user_prefs"] = saved
    except Exception:
        st.session_state["user_prefs"] = base_prefs


def _logout_current_user() -> None:
    auth_service.revoke_session(str(st.session_state.get("auth_session_token", "")))
    st.session_state.auth_user = None
    st.session_state.auth_session_token = ""
    st.session_state.auth_error = ""
    st.session_state.auth_mode = "login"
    st.session_state.pop("_prefs_loaded_for", None)


avatar_title = escape(f"HOSE Analytics · {current_user['full_name']} ({current_user['email']})")
avatar_initials = escape(str(current_user.get("initials", "RD")))

with st.sidebar:
    st.html(
        f'<div class="sv-rail-brand-wrap notranslate" translate="no" title="{avatar_title}">'
        '<div class="sv-rail-logo notranslate" translate="no" aria-hidden="true">monitoring</div>'
        f'<div class="sv-rail-user-badge notranslate" translate="no">{avatar_initials}</div>'
        "</div>"
    )

    for label in PRIMARY_RAIL:
        _path, _grp, icon, tip = NAV[label]
        is_active = st.session_state.hose_nav == label
        disp_tip = t(f"nav.{label}", active_lang, tip)
        st.button(
            "",
            icon=icon,
            key=f"nav_{label}",
            type="primary" if is_active else "secondary",
            help=disp_tip,
            on_click=_select_nav_page,
            args=(label,),
        )

    st.html('<div class="sv-rail-divider"></div>')

    for label in SECONDARY_RAIL:
        _path, _grp, icon, tip = NAV[label]
        is_active = st.session_state.hose_nav == label
        disp_tip = t(f"nav.{label}", active_lang, tip)
        st.button(
            "",
            icon=icon,
            key=f"nav_{label}",
            type="primary" if is_active else "secondary",
            help=disp_tip,
            on_click=_select_nav_page,
            args=(label,),
        )

    st.button(
        "",
        icon=":material/logout:",
        key="nav_logout",
        type="secondary",
        help=f"{t('acct.logout', active_lang)} ({current_user['full_name']})",
        on_click=_logout_current_user,
    )

# Custom Floating Top Header Bar (replaces hidden Streamlit default chrome)
active_label = st.session_state.hose_nav
page_path, group_name, _icon, _tip = NAV[active_label]

bar_left, bar_mid, bar_right = st.columns([1.8, 1.35, 1.55], vertical_alignment="center")
with bar_left:
    render_top_bar(
        t(f"grp.{group_name}", active_lang, group_name),
        t(f"nav.{active_label}", active_lang, active_label),
        status_text=f"{user_prefs['country']} · {user_prefs['currency']} · {active_lang.upper()}",
    )
with bar_mid:
    horizon_pairs = (
        [("6 tháng", "6 months"), ("1 năm", "1 year"), ("Toàn bộ", "All")]
        if active_lang == "en"
        else [("6 tháng", "6 tháng"), ("1 năm", "1 năm"), ("Toàn bộ", "Toàn bộ")]
    )
    disp_to_internal = {disp: canon for canon, disp in horizon_pairs}
    internal_to_disp = {canon: disp for canon, disp in horizon_pairs}
    chosen_disp = st.segmented_control(
        "Time horizon" if active_lang == "en" else "Khung thời gian",
        options=[disp for _, disp in horizon_pairs],
        default=internal_to_disp.get(st.session_state.global_horizon, horizon_pairs[1][1]),
        selection_mode="single",
        label_visibility="collapsed",
        key=f"topbar_horizon_{active_lang}",
    )
    if chosen_disp and chosen_disp in disp_to_internal:
        st.session_state.global_horizon = disp_to_internal[chosen_disp]
with bar_right:
    theme_col, acct_col = st.columns([0.24, 1.76], vertical_alignment="center", gap="small")
    with theme_col:
        is_dark_now = active_theme == "dark"
        toggle_help = (
            ("Switch to Light mode" if is_dark_now else "Switch to Dark mode")
            if active_lang == "en"
            else ("Chuyển sang chế độ Sáng (nền trắng)" if is_dark_now else "Chuyển sang chế độ Tối (nền đen)")
        )
        st.button(
            "",
            icon=":material/light_mode:" if is_dark_now else ":material/dark_mode:",
            key="workspace_theme_toggle",
            type="secondary",
            help=toggle_help,
            on_click=_toggle_workspace_theme,
        )
    with acct_col:
        render_account_header_widget(current_user, user_prefs, auth_service)

if st.session_state.get("oauth_link_notice"):
    st.success(st.session_state.pop("oauth_link_notice"))
if st.session_state.get("oauth_link_error"):
    st.error(st.session_state.pop("oauth_link_error"))

_run_page_fast(ROOT / page_path)

# Floating HOSE AI Assistant quick-chat bubble on every workspace page (never on Login)
render_floating_ai_bubble(current_user, active_page=active_label, lang=active_lang)
