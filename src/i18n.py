"""Bilingual UI translation catalog (Vietnamese / English).

Stock tickers, technical indicator acronyms (RSI-14, PCA, MACD, OHLCV), and raw
financial series remain untouched across language switches.
"""
from __future__ import annotations

TRANSLATIONS: dict[str, dict[str, str]] = {
    # Navigation & Groups
    "nav.Tổng quan": {"vi": "Tổng quan", "en": "Overview"},
    "nav.Tra cứu mã": {"vi": "Tra cứu mã", "en": "Stock Lookup"},
    "nav.Dữ liệu": {"vi": "Dữ liệu", "en": "Data Manager"},
    "nav.Chất lượng dữ liệu": {"vi": "Chất lượng dữ liệu", "en": "Data Quality"},
    "nav.Analytics": {"vi": "Analytics", "en": "Analytics"},
    "nav.Phân cụm": {"vi": "Phân cụm", "en": "Clustering"},
    "nav.Mô hình & Giao dịch": {"vi": "Mô hình & Giao dịch", "en": "Models & Trade"},
    "nav.Dự báo & Paper Trading": {"vi": "Mô hình & Giao dịch", "en": "Models & Trade"},
    "nav.Stock Prediction Simulator": {"vi": "Stock Prediction Simulator", "en": "Stock Prediction Simulator"},
    "nav.HOSE AI Assistant": {"vi": "HOSE AI Assistant", "en": "HOSE AI Assistant"},
    "nav.Settings": {"vi": "Cài đặt", "en": "Settings"},
    "grp.Workspace": {"vi": "Không gian làm việc", "en": "Workspace"},
    "grp.Records": {"vi": "Dữ liệu", "en": "Records"},
    "grp.Intelligence": {"vi": "Phân tích & ML", "en": "Intelligence"},
    "grp.Execution": {"vi": "Dự báo & Giao dịch", "en": "Execution"},
    "grp.System": {"vi": "Hệ thống", "en": "System"},
    "topbar.quick_trade": {"vi": "Mô phỏng ngay", "en": "Simulate"},
    # Account Profile & 7-Item Menu
    "acct.edit_profile": {"vi": "Hồ sơ & Tài khoản", "en": "Account & Profile"},
    "acct.profile": {"vi": "1. Hồ sơ cá nhân", "en": "1. Personal profile"},
    "acct.deposit": {"vi": "2. Nạp tiền (Vốn ảo)", "en": "2. Virtual deposit"},
    "acct.deposit_history": {"vi": "3. Lịch sử nạp tiền", "en": "3. Deposit history"},
    "acct.play_history": {"vi": "4. Lịch sử chơi thử nghiệm", "en": "4. Prediction history"},
    "acct.settings": {"vi": "5. Cài đặt tài khoản", "en": "5. Account settings"},
    "acct.security": {"vi": "6. Bảo mật", "en": "6. Security"},
    "acct.logout": {"vi": "7. Đăng xuất", "en": "7. Sign out"},
    "acct.open_settings": {"vi": "Mở trang Cài đặt", "en": "Open Settings page"},
    "acct.virtual_notice": {
        "vi": "Đây là số dư mô phỏng phục vụ học tập và Paper Trading — không phát sinh tiền thật, không hỗ trợ ngân hàng và không thể rút tiền.",
        "en": "Simulated balance only for practice and Paper Trading — no real money, no bank integration, and no withdrawals.",
    },
    # Settings Page
    "set.kicker": {"vi": "SYSTEM / SETTINGS", "en": "SYSTEM / SETTINGS"},
    "set.title": {"vi": "Cài đặt cá nhân & Khu vực", "en": "Personal & Regional Settings"},
    "set.sub": {
        "vi": "Quản lý ngôn ngữ, quốc gia/khu vực, tiền tệ hiển thị (VND/USD), múi giờ và định dạng ngày theo từng tài khoản.",
        "en": "Configure interface language, country/region, display currency (VND/USD), timezone, and date format per account.",
    },
    "set.lang_sec": {"vi": "Ngôn ngữ giao diện", "en": "Interface language"},
    "set.country_sec": {"vi": "Quốc gia & Khu vực sử dụng", "en": "Country & Region"},
    "set.currency_sec": {"vi": "Đơn vị tiền tệ hiển thị", "en": "Display currency"},
    "set.tz_sec": {"vi": "Múi giờ & Định dạng ngày", "en": "Timezone & Date format"},
    "set.save_btn": {"vi": "Lưu thay đổi", "en": "Save changes"},
    "set.saved_ok": {"vi": "Đã lưu cài đặt vào tài khoản của bạn.", "en": "Settings saved to your account."},
    # Clustering Page
    "cls.title": {"vi": "Phân cụm cổ phiếu trực quan", "en": "Interactive Stock Clustering"},
    "cls.sub": {
        "vi": "Phân nhóm cổ phiếu HOSE theo hành vi lợi suất, biến động và thanh khoản kèm biểu đồ PCA 2D và giải thích tự động.",
        "en": "Group HOSE stocks by return, volatility, and liquidity behavior with interactive 2D PCA charts and automated explanations.",
    },
    "cls.run_btn": {"vi": "Bắt đầu phân cụm", "en": "Run clustering"},
    "cls.advanced": {"vi": "Cài đặt nâng cao", "en": "Advanced settings"},
    "cls.mode_label": {"vi": "Chế độ phân tích", "en": "Analysis mode"},
    "cls.mode_single": {"vi": "Một mã cổ phiếu", "en": "Single stock"},
    "cls.mode_multi": {"vi": "Nhiều mã cổ phiếu", "en": "Selected stocks"},
    "cls.mode_market": {"vi": "Toàn bộ thị trường HOSE", "en": "All HOSE market"},
    "cls.explain_title": {"vi": "Giải thích kết quả phân cụm", "en": "Clustering Explanation"},
    "cls.lookup_title": {"vi": "Tra cứu một mã trong kết quả phân cụm", "en": "Lookup Stock in Cluster Results"},
    "cls.export_title": {"vi": "Xuất báo cáo phân cụm", "en": "Export Clustering Report"},
    # Simulator
    "sim.title": {"vi": "Stock Prediction Simulator", "en": "Stock Prediction Simulator"},
    "sim.sub": {
        "vi": "Mô phỏng dự đoán xu hướng cổ phiếu HOSE theo dữ liệu thị trường và lịch giao dịch chuẩn, sử dụng 100% tiền ảo.",
        "en": "Predict HOSE stock price direction using market data and official exchange schedule with 100% virtual currency.",
    },
}

COUNTRY_LABELS: dict[str, dict[str, str]] = {
    "vi": {"VN": "Việt Nam", "US": "United States", "SG": "Singapore", "OTHER": "Khác / Other"},
    "en": {"VN": "Vietnam", "US": "United States", "SG": "Singapore", "OTHER": "Other"},
}


def _active_language() -> str:
    try:
        import streamlit as st

        prefs = st.session_state.get("user_prefs") or {}
        val = str(prefs.get("language") or st.session_state.get("auth_language") or "vi")
        return "en" if val.strip().lower() == "en" else "vi"
    except Exception:
        return "vi"


def tr(vi: str, en: str, lang: str | None = None) -> str:
    """Return English or Vietnamese copy based on explicit lang or active user preference."""
    active = lang if lang is not None else _active_language()
    return en if str(active).strip().lower() == "en" else vi


def t(key: str, lang: str = "vi", default: str | None = None) -> str:
    clean_lang = "en" if str(lang).strip().lower() == "en" else "vi"
    entry = TRANSLATIONS.get(key)
    if entry:
        return entry.get(clean_lang) or entry.get("vi") or (default or key)
    return default or key
