from __future__ import annotations

import json
from pathlib import Path
import streamlit as st

from src.dashboard_ui import render_page_header, render_section_heading

ROOT = Path(__file__).resolve().parents[1]
SETTINGS_PATH = ROOT / "data" / "user_settings.json"
DEFAULTS = {
    "language": "vi",
    "country": "VN",
    "currency": "USD",
    "date_format": "DD/MM/YYYY",
    "timezone": "Asia/Ho_Chi_Minh",
}


def load_settings() -> dict[str, str]:
    try:
        saved = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
        return {**DEFAULTS, **saved}
    except (OSError, ValueError, TypeError):
        return DEFAULTS.copy()


def save_settings(value: dict[str, str]) -> None:
    SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
    SETTINGS_PATH.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


cfg = load_settings()
st.session_state.setdefault("settings_language", cfg["language"])
st.session_state.setdefault("settings_country", cfg["country"])
st.session_state.setdefault("settings_currency", cfg["currency"])
st.session_state.setdefault("settings_date_format", cfg["date_format"])
st.session_state.setdefault("settings_timezone", cfg["timezone"])

render_page_header(
    "SYSTEM / SETTINGS",
    "Cài đặt không gian làm việc",
    "Tùy chỉnh ngôn ngữ, khu vực, tiền tệ hiển thị và định dạng thời gian cho workspace cục bộ.",
)

left_col, right_col = st.columns([1.45, 1], gap="large")

with left_col:
    with st.container(border=True):
        render_section_heading(
            "Tùy chọn khu vực & hiển thị",
            "Bản hiện tại hỗ trợ cấu hình Tiếng Việt và English; thay đổi được lưu trực tiếp trên máy chủ cục bộ.",
        )
        with st.form("user_preferences"):
            c1, c2 = st.columns(2)
            language = c1.selectbox(
                "Ngôn ngữ giao diện",
                ["vi", "en"],
                format_func=lambda x: "Tiếng Việt" if x == "vi" else "English",
                index=0 if st.session_state.settings_language == "vi" else 1,
            )
            country_opts = ["VN", "US", "SG", "JP", "KR", "GB"]
            country_labels = {
                "VN": "Việt Nam",
                "US": "United States",
                "SG": "Singapore",
                "JP": "Japan",
                "KR": "South Korea",
                "GB": "United Kingdom",
            }
            country = c2.selectbox(
                "Quốc gia / khu vực cư trú",
                country_opts,
                format_func=lambda x: country_labels[x],
                index=country_opts.index(st.session_state.settings_country)
                if st.session_state.settings_country in country_opts
                else 0,
            )
            c3, c4 = st.columns(2)
            currency_opts = ["USD", "VND", "SGD", "JPY", "KRW", "EUR"]
            currency = c3.selectbox(
                "Tiền tệ hiển thị",
                currency_opts,
                index=currency_opts.index(st.session_state.settings_currency)
                if st.session_state.settings_currency in currency_opts
                else 0,
            )
            date_opts = ["DD/MM/YYYY", "MM/DD/YYYY", "YYYY-MM-DD"]
            date_format = c4.selectbox(
                "Định dạng ngày",
                date_opts,
                index=date_opts.index(st.session_state.settings_date_format)
                if st.session_state.settings_date_format in date_opts
                else 0,
            )
            tz_opts = [
                "Asia/Ho_Chi_Minh",
                "America/New_York",
                "Asia/Singapore",
                "Asia/Tokyo",
                "Europe/London",
            ]
            timezone = st.selectbox(
                "Múi giờ",
                tz_opts,
                index=tz_opts.index(st.session_state.settings_timezone)
                if st.session_state.settings_timezone in tz_opts
                else 0,
            )
            save = st.form_submit_button(
                "Lưu cài đặt",
                icon=":material/save:",
                type="primary",
                width="stretch",
            )
            if save:
                value = {
                    "language": language,
                    "country": country,
                    "currency": currency,
                    "date_format": date_format,
                    "timezone": timezone,
                }
                save_settings(value)
                for k, v in value.items():
                    st.session_state["settings_" + k] = v
                st.success("Đã lưu tùy chọn trên máy chủ ứng dụng.")

with right_col:
    with st.container(border=True):
        render_section_heading(
            "Quyền riêng tư & phạm vi cài đặt",
            "Ghi chú về phạm vi lưu trữ cấu hình cục bộ.",
        )
        st.info(
            "Quốc gia cư trú, quốc tịch và ngôn ngữ là các khái niệm khác nhau. Cài đặt quốc gia ở đây chỉ "
            "dùng cho trải nghiệm/định dạng, không tự xác định quốc tịch, tư cách pháp lý hay quyền giao dịch.",
            icon=":material/shield:",
        )
        st.caption(
            "Tiền tệ hiển thị không tự động chuyển đổi số dư tài khoản. "
            "Tài khoản mô phỏng chứng khoán quốc tế hiện được ghi sổ bằng USD."
        )
        st.caption(f"Tệp cấu hình: `{SETTINGS_PATH.relative_to(ROOT)}`")
