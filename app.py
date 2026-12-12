from __future__ import annotations

import runpy
from pathlib import Path
import streamlit as st

from src.dashboard_ui import apply_dashboard_style, render_top_bar

st.set_page_config(
    page_title="HOSE Analytics · Research Workspace",
    page_icon=":material/monitoring:",
    layout="wide",
    initial_sidebar_state="expanded",
)
apply_dashboard_style()

ROOT = Path(__file__).parent

# (page_path, breadcrumb_group, material_icon, tooltip)
NAV: dict[str, tuple[str, str, str, str]] = {
    "Tổng quan": ("pages/01_Tong_quan.py", "Workspace", ":material/grid_view:", "Tổng quan thị trường HOSE"),
    "Tra cứu mã": ("pages/06_Du_bao.py", "Records", ":material/candlestick_chart:", "Tra cứu mã & bảng giá HOSE"),
    "Dữ liệu": ("pages/02_Quan_ly_du_lieu.py", "Records", ":material/database:", "Quản lý dữ liệu OHLCV"),
    "Chất lượng dữ liệu": ("pages/03_Chat_luong_du_lieu.py", "Records", ":material/verified_user:", "Kiểm định chất lượng dữ liệu"),
    "Analytics": ("pages/04_Phan_tich_du_lieu.py", "Intelligence", ":material/monitoring:", "Phân tích dữ liệu khám phá"),
    "Phân cụm": ("pages/05_Machine_Learning.py", "Intelligence", ":material/hub:", "Phân cụm doanh nghiệp (ML)"),
    "Dự báo & Paper Trading": ("pages/07_Mo_hinh.py", "Execution", ":material/account_balance_wallet:", "Mô hình dự báo & Paper Trading"),
    "Settings": ("pages/08_Settings.py", "System", ":material/settings:", "Cài đặt hệ thống"),
}

PRIMARY_RAIL = [
    "Tổng quan",
    "Tra cứu mã",
    "Analytics",
    "Phân cụm",
    "Dự báo & Paper Trading",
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

with st.sidebar:
    st.html('<div class="sv-rail-logo" title="HOSE Analytics">monitoring</div>')

    for label in PRIMARY_RAIL:
        _path, _grp, icon, tip = NAV[label]
        is_active = st.session_state.hose_nav == label
        if st.button(
            "",
            icon=icon,
            key=f"nav_{label}",
            type="primary" if is_active else "secondary",
            help=tip,
        ):
            st.session_state.hose_nav = label
            st.rerun()

    st.html('<div class="sv-rail-divider"></div>')

    for label in SECONDARY_RAIL:
        _path, _grp, icon, tip = NAV[label]
        is_active = st.session_state.hose_nav == label
        if st.button(
            "",
            icon=icon,
            key=f"nav_{label}",
            type="primary" if is_active else "secondary",
            help=tip,
        ):
            st.session_state.hose_nav = label
            st.rerun()

    st.html('<div class="sv-rail-avatar" title="Research Desk · HOSE Paper Account">RD</div>')

# Top Verity-style Floating Header Bar
active_label = st.session_state.hose_nav
page_path, group_name, _icon, _tip = NAV[active_label]

bar_left, bar_mid, bar_right = st.columns([2.0, 1.75, 0.95], vertical_alignment="center")
with bar_left:
    render_top_bar(
        group_name,
        active_label,
        status_text="HOSE · CafeF Dataset",
    )
with bar_mid:
    horizon = st.segmented_control(
        "Khung thời gian",
        options=["6 tháng", "1 năm", "Toàn bộ"],
        default=st.session_state.global_horizon,
        selection_mode="single",
        label_visibility="collapsed",
        key="topbar_horizon",
    )
    if horizon:
        st.session_state.global_horizon = horizon
with bar_right:
    with st.container(horizontal=True, horizontal_alignment="right"):
        if st.button(
            "Giao dịch",
            icon=":material/add:",
            type="primary",
            key="topbar_quick_trade",
            help="Mở nhanh trung tâm dự báo & Paper Trading",
        ):
            st.session_state.hose_nav = "Dự báo & Paper Trading"
            st.rerun()

runpy.run_path(str(ROOT / page_path), run_name="__main__")
