"""HOSE exchange trading calendar, intraday sessions, holiday handling, and horizon scheduling."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from typing import Iterable
from zoneinfo import ZoneInfo

HOSE_TZ = ZoneInfo("Asia/Ho_Chi_Minh")

# Standard fixed & observed Vietnam exchange holidays (extensible via config/holidays).
DEFAULT_VN_HOLIDAYS: frozenset[date] = frozenset({
    # 2025
    date(2025, 1, 1),
    date(2025, 1, 27), date(2025, 1, 28), date(2025, 1, 29), date(2025, 1, 30), date(2025, 1, 31),
    date(2025, 4, 7),
    date(2025, 4, 30), date(2025, 5, 1),
    date(2025, 9, 1), date(2025, 9, 2),
    # 2026
    date(2026, 1, 1),
    date(2026, 2, 16), date(2026, 2, 17), date(2026, 2, 18), date(2026, 2, 19), date(2026, 2, 20),
    date(2026, 4, 26), date(2026, 4, 27),
    date(2026, 4, 30), date(2026, 5, 1),
    date(2026, 9, 2),
    # 2027
    date(2027, 1, 1),
    date(2027, 2, 5), date(2027, 2, 8), date(2027, 2, 9), date(2027, 2, 10), date(2027, 2, 11),
    date(2027, 4, 16),
    date(2027, 4, 30), date(2027, 5, 1), date(2027, 9, 2),
})

SESSION_LABELS_VI = {
    "ATO": "Phiên định kỳ mở cửa (ATO 09:00–09:15)",
    "MORNING_CONTINUOUS": "Phiên liên tục sáng (09:15–11:30)",
    "LUNCH_BREAK": "Nghỉ giữa phiên (11:30–13:00)",
    "AFTERNOON_CONTINUOUS": "Phiên liên tục chiều (13:00–14:30)",
    "ATC": "Phiên định kỳ đóng cửa (ATC 14:30–14:45)",
    "PRE_MARKET": "Trước giờ mở cửa (< 09:00)",
    "AFTER_HOURS": "Ngoài giờ giao dịch (> 14:45)",
    "WEEKEND": "Cuối tuần (Thị trường đóng cửa)",
    "HOLIDAY": "Ngày nghỉ lễ Việt Nam (Thị trường đóng cửa)",
    "HALTED": "Thị trường tạm dừng giao dịch",
}

HORIZON_SECONDS: dict[str, int] = {
    "30s": 30,
    "1m": 60,
    "5m": 5 * 60,
    "15m": 15 * 60,
    "30m": 30 * 60,
}


@dataclass(frozen=True)
class HOSESessionState:
    code: str
    label_vi: str
    is_open: bool
    is_trading_day: bool
    local_time: datetime
    session_close_utc: datetime | None


def _ensure_utc(dt: datetime | None) -> datetime:
    if dt is None:
        return datetime.now(timezone.utc)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def get_hose_session_state(
    now: datetime | None = None,
    *,
    holidays: Iterable[date] | None = None,
    market_halted: bool = False,
) -> HOSESessionState:
    """Inspect HOSE trading calendar & session state in Asia/Ho_Chi_Minh (UTC+7)."""
    utc_now = _ensure_utc(now)
    vn_now = utc_now.astimezone(HOSE_TZ)
    holiday_set = set(DEFAULT_VN_HOLIDAYS)
    if holidays is not None:
        holiday_set.update(holidays)

    if market_halted:
        return HOSESessionState(
            code="HALTED",
            label_vi=SESSION_LABELS_VI["HALTED"],
            is_open=False,
            is_trading_day=vn_now.weekday() < 5 and vn_now.date() not in holiday_set,
            local_time=vn_now,
            session_close_utc=None,
        )

    today = vn_now.date()
    if vn_now.weekday() >= 5:
        return HOSESessionState(
            code="WEEKEND",
            label_vi=SESSION_LABELS_VI["WEEKEND"],
            is_open=False,
            is_trading_day=False,
            local_time=vn_now,
            session_close_utc=None,
        )
    if today in holiday_set:
        return HOSESessionState(
            code="HOLIDAY",
            label_vi=SESSION_LABELS_VI["HOLIDAY"],
            is_open=False,
            is_trading_day=False,
            local_time=vn_now,
            session_close_utc=None,
        )

    t = vn_now.time()
    session_close_vn = datetime.combine(today, time(14, 45, 0), tzinfo=HOSE_TZ)
    session_close_utc = session_close_vn.astimezone(timezone.utc)

    if t < time(9, 0):
        code, is_open = "PRE_MARKET", False
    elif t < time(9, 15):
        code, is_open = "ATO", True
    elif t < time(11, 30):
        code, is_open = "MORNING_CONTINUOUS", True
    elif t < time(13, 0):
        code, is_open = "LUNCH_BREAK", False
    elif t < time(14, 30):
        code, is_open = "AFTERNOON_CONTINUOUS", True
    elif t < time(14, 45):
        code, is_open = "ATC", True
    else:
        code, is_open = "AFTER_HOURS", False

    return HOSESessionState(
        code=code,
        label_vi=SESSION_LABELS_VI[code],
        is_open=is_open,
        is_trading_day=True,
        local_time=vn_now,
        session_close_utc=session_close_utc if t < time(14, 45) else None,
    )


def compute_prediction_expiry(
    horizon_code: str,
    now: datetime | None = None,
    *,
    market_mode: str = "REAL_MARKET_DATA",
    holidays: Iterable[date] | None = None,
    market_halted: bool = False,
) -> tuple[datetime, HOSESessionState]:
    """Compute UTC expiration timestamp for a prediction horizon ('1m','5m','15m','30m','EOD').

    In REAL_MARKET_DATA mode, EOD ('Đến cuối phiên') requires an active HOSE trading day before 14:45.
    In SIMULATED_MARKET mode, EOD maps cleanly to 60 minutes if outside regular HOSE hours so practice remains testable.
    """
    utc_now = _ensure_utc(now)
    state = get_hose_session_state(utc_now, holidays=holidays, market_halted=market_halted)
    code = str(horizon_code).strip()

    if code == "30s" and market_mode != "SIMULATED_MARKET":
        raise ValueError("Khung 30s chỉ hỗ trợ trong chế độ luyện tập SIMULATED_MARKET.")

    if code in HORIZON_SECONDS:
        return utc_now + timedelta(seconds=HORIZON_SECONDS[code]), state

    if code == "EOD":
        if state.session_close_utc is not None and utc_now < state.session_close_utc and not market_halted:
            return state.session_close_utc, state
        if market_mode == "SIMULATED_MARKET":
            return utc_now + timedelta(minutes=60), state
        raise ValueError(
            f"Không thể đặt dự đoán Đến cuối phiên ở chế độ dữ liệu thật khi sàn đang ở trạng thái: {state.label_vi}."
        )

    raise ValueError(f"Khung thời gian dự đoán không hợp lệ: {horizon_code}")
