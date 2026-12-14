"""Domain services for Stock Prediction Simulator: users, virtual accounts, bets, settlement, history."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Mapping

import pandas as pd

from src.logging_utils import get_logger
from src.simulator.store import (
    AccountIsolationError,
    DEFAULT_VIRTUAL_CAPITAL_USD,
    DoubleSettlementError,
    FutureDataError,
    InsufficientBalanceError,
    PredictionLockedError,
    SimulatorError,
    SimulatorStore,
)

logger = get_logger("hose_analytics.simulator")

VALID_DIRECTIONS = ("UP", "DOWN")
VALID_HORIZONS = ("30s", "1m", "5m", "15m", "30m", "EOD")
OPEN_STATES = ("OPEN", "WAITING_DATA")
FINAL_STATES = ("WIN", "LOSS", "DRAW")


@dataclass(frozen=True)
class PredictionRules:
    reward_rate: float = 0.85
    draw_threshold_pct: float = 0.0
    min_stake_usd: float = 10.0
    max_stake_usd: float = 5_000.0


def _ensure_utc_iso(ts: datetime | str | None) -> str:
    if ts is None:
        return datetime.now(timezone.utc).isoformat()
    if isinstance(ts, datetime):
        dt = ts.replace(tzinfo=timezone.utc) if ts.tzinfo is None else ts.astimezone(timezone.utc)
        return dt.isoformat()
    parsed = pd.Timestamp(ts)
    if pd.isna(parsed):
        raise SimulatorError("Timestamp không hợp lệ.")
    if parsed.tzinfo is None:
        parsed = parsed.tz_localize("UTC")
    else:
        parsed = parsed.tz_convert("UTC")
    return parsed.isoformat()


class UserAccountService:
    """Manages isolated simulator user identities linked to AuthService or isolated demo accounts."""

    def __init__(self, store: SimulatorStore):
        self.store = store

    def ensure_user(
        self,
        user_id: str,
        *,
        username: str = "",
        full_name: str = "Trader",
        email: str = "",
        account_mode: str = "DEMO",
        initial_capital_usd: float = DEFAULT_VIRTUAL_CAPITAL_USD,
    ) -> dict[str, Any]:
        uid = str(user_id).strip()
        if not uid:
            raise SimulatorError("user_id không được để trống.")
        uname = (username or uid).strip()
        fname = (full_name or uname).strip()
        clean_email = (email or "").strip().lower()
        now_iso = datetime.now(timezone.utc).isoformat()
        cap = float(initial_capital_usd)
        if cap < 0:
            raise SimulatorError("Vốn khởi tạo không được âm.")

        with self.store.connect(immediate=True) as conn:
            existing = conn.execute("SELECT * FROM sim_users WHERE user_id = ?", (uid,)).fetchone()
            if existing is None:
                conn.execute(
                    """
                    INSERT INTO sim_users (user_id, username, full_name, email, account_mode, created_at_utc, updated_at_utc)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (uid, uname, fname, clean_email, str(account_mode), now_iso, now_iso),
                )
            else:
                conn.execute(
                    """
                    UPDATE sim_users
                    SET username = ?, full_name = ?, email = ?, updated_at_utc = ?
                    WHERE user_id = ?
                    """,
                    (uname, fname, clean_email, now_iso, uid),
                )

            acct = conn.execute("SELECT 1 FROM sim_accounts WHERE user_id = ?", (uid,)).fetchone()
            if acct is None:
                conn.execute(
                    """
                    INSERT INTO sim_accounts (
                        user_id, initial_capital_usd, cash_balance_usd, total_topped_up_usd,
                        total_won_usd, total_lost_usd, total_predictions, wins, losses, draws,
                        created_at_utc, updated_at_utc
                    ) VALUES (?, ?, ?, 0, 0, 0, 0, 0, 0, 0, ?, ?)
                    """,
                    (uid, cap, cap, now_iso, now_iso),
                )
                conn.execute(
                    """
                    INSERT INTO sim_cash_ledger (
                        user_id, prediction_id, movement_type, amount_usd, balance_after_usd, note, created_at_utc
                    ) VALUES (?, NULL, 'INITIAL_GRANT', ?, ?, ?, ?)
                    """,
                    (uid, cap, cap, "Cấp vốn ảo khởi tạo mặc định ($10,000 USD ảo)", now_iso),
                )

            row = conn.execute("SELECT * FROM sim_users WHERE user_id = ?", (uid,)).fetchone()
        return dict(row)

    def resolve_auth_user(self, auth_user: Mapping[str, Any] | None) -> dict[str, Any]:
        """Bind authenticated user cleanly to an isolated simulator profile (or sandbox demo_guest)."""
        if auth_user and auth_user.get("user_id") is not None:
            uid = f"auth_{auth_user['user_id']}"
            return self.ensure_user(
                uid,
                username=str(auth_user.get("username") or uid),
                full_name=str(auth_user.get("full_name") or "HOSE Trader"),
                email=str(auth_user.get("email") or ""),
                account_mode="REGISTERED",
            )
        return self.ensure_user(
            "demo_guest",
            username="demo_guest",
            full_name="Tài khoản thử nghiệm",
            email="",
            account_mode="DEMO",
        )


class PaperAccountService:
    """Virtual USD cash & performance ledger backed by transactional SQLite."""

    def __init__(self, store: SimulatorStore):
        self.store = store

    def get_account(self, user_id: str, *, min_stake_usd: float = 10.0) -> dict[str, Any]:
        uid = str(user_id).strip()
        with self.store.connect() as conn:
            row = conn.execute(
                """
                SELECT a.*, u.username, u.full_name, u.account_mode
                FROM sim_accounts a
                JOIN sim_users u ON u.user_id = a.user_id
                WHERE a.user_id = ?
                """,
                (uid,),
            ).fetchone()
        if row is None:
            raise SimulatorError(f"Không tìm thấy tài khoản mô phỏng cho user '{uid}'.")
        d = dict(row)
        total = int(d["total_predictions"])
        wins = int(d["wins"])
        decided = wins + int(d["losses"])
        d["win_rate_pct"] = (wins / decided * 100.0) if decided > 0 else 0.0
        d["overall_win_rate_pct"] = (wins / total * 100.0) if total > 0 else 0.0
        d["net_pnl_usd"] = float(d["total_won_usd"]) - float(d["total_lost_usd"])
        d["is_out_of_capital"] = float(d["cash_balance_usd"]) < float(min_stake_usd) - 1e-9
        return d

    def top_up_virtual_capital(
        self,
        user_id: str,
        amount_usd: float = DEFAULT_VIRTUAL_CAPITAL_USD,
        *,
        note: str = "Cấp thêm vốn ảo mô phỏng",
    ) -> dict[str, Any]:
        """Grant additional virtual USD capital only; zero real payment or withdrawal support."""
        uid = str(user_id).strip()
        amt = float(amount_usd)
        if not (0.0 < amt <= 100_000.0):
            raise SimulatorError("Số vốn ảo nạp thêm phải từ $0.01 đến $100,000 USD mỗi lần.")
        now_iso = datetime.now(timezone.utc).isoformat()
        with self.store.connect(immediate=True) as conn:
            row = conn.execute(
                "SELECT cash_balance_usd, initial_capital_usd FROM sim_accounts WHERE user_id = ?",
                (uid,),
            ).fetchone()
            if row is None:
                raise SimulatorError(f"Không tìm thấy tài khoản cho user '{uid}'.")
            new_bal = float(row["cash_balance_usd"]) + amt
            new_init = float(row["initial_capital_usd"]) + amt
            conn.execute(
                """
                UPDATE sim_accounts
                SET cash_balance_usd = ?,
                    initial_capital_usd = ?,
                    total_topped_up_usd = total_topped_up_usd + ?,
                    updated_at_utc = ?
                WHERE user_id = ?
                """,
                (new_bal, new_init, amt, now_iso, uid),
            )
            conn.execute(
                """
                INSERT INTO sim_cash_ledger (
                    user_id, prediction_id, movement_type, amount_usd, balance_after_usd, note, created_at_utc
                ) VALUES (?, NULL, 'VIRTUAL_TOPUP', ?, ?, ?, ?)
                """,
                (uid, amt, new_bal, str(note).strip() or "Nạp vốn ảo", now_iso),
            )
        logger.info("Virtual top-up +$%.2f for user=%s (new balance=$%.2f)", amt, uid, new_bal)
        return self.get_account(uid)


class PredictionService:
    """Places immutable UP/DOWN market predictions with anti-lookahead & balance guarantees."""

    def __init__(self, store: SimulatorStore, rules: PredictionRules | None = None):
        self.store = store
        self.rules = rules or PredictionRules()

    def preview_payout(self, stake_usd: float, rules: PredictionRules | None = None) -> dict[str, float]:
        r = rules or self.rules
        stake = max(0.0, float(stake_usd))
        reward = round(stake * r.reward_rate, 4)
        return {
            "stake_usd": round(stake, 4),
            "reward_rate_pct": round(r.reward_rate * 100.0, 2),
            "draw_threshold_pct": round(r.draw_threshold_pct * 100.0, 4),
            "win_reward_usd": reward,
            "win_total_return_usd": round(stake + reward, 4),
            "loss_penalty_usd": round(stake, 4),
        }

    def place_prediction(
        self,
        *,
        user_id: str,
        ticker: str,
        direction: str,
        horizon_code: str,
        stake_usd: float,
        entry_price: float,
        entry_time_utc: datetime | str,
        expires_at_utc: datetime | str,
        data_timestamp_utc: datetime | str | None = None,
        market_mode: str = "REAL_MARKET_DATA",
        data_status: str = "HISTORICAL",
        reward_rate: float | None = None,
        draw_threshold_pct: float | None = None,
        note: str = "",
    ) -> dict[str, Any]:
        uid = str(user_id).strip()
        sym = str(ticker).strip().upper()
        dir_code = str(direction).strip().upper()
        horizon = str(horizon_code).strip()
        stake = float(stake_usd)
        entry_px = float(entry_price)
        r_rate = self.rules.reward_rate if reward_rate is None else float(reward_rate)
        d_thresh = self.rules.draw_threshold_pct if draw_threshold_pct is None else float(draw_threshold_pct)

        if not sym:
            raise SimulatorError("Mã cổ phiếu không được để trống.")
        if dir_code not in VALID_DIRECTIONS:
            raise SimulatorError("Hướng dự đoán chỉ được là UP hoặc DOWN.")
        if horizon not in VALID_HORIZONS:
            raise SimulatorError(f"Khung thời gian không hợp lệ: {horizon}")
        if entry_px <= 0 or str(data_status).upper() == "UNAVAILABLE":
            raise SimulatorError(f"Mã {sym} chưa có giá hợp lệ để đặt dự đoán.")
        if stake < self.rules.min_stake_usd - 1e-9 or stake > self.rules.max_stake_usd + 1e-9:
            raise SimulatorError(
                f"Số vốn tham gia phải từ ${self.rules.min_stake_usd:,.0f} đến ${self.rules.max_stake_usd:,.0f} USD ảo."
            )
        if not (0.05 <= r_rate <= 2.0):
            raise SimulatorError("Tỷ lệ thưởng cấu hình phải nằm trong [5%, 200%].")
        if d_thresh < 0:
            raise SimulatorError("Ngưỡng hòa không được âm.")

        entry_iso = _ensure_utc_iso(entry_time_utc)
        exp_iso = _ensure_utc_iso(expires_at_utc)
        if pd.Timestamp(exp_iso) <= pd.Timestamp(entry_iso):
            raise SimulatorError("Thời gian kết thúc phải lớn hơn thời gian đặt dự đoán.")

        # Anti-lookahead guard: placement price timestamp cannot be from the future.
        if data_timestamp_utc is not None:
            data_iso = _ensure_utc_iso(data_timestamp_utc)
            if pd.Timestamp(data_iso) > pd.Timestamp(entry_iso) + pd.Timedelta(seconds=1):
                raise FutureDataError(
                    "Không được sử dụng giá có timestamp ở tương lai để xác định giá đặt dự đoán."
                )

        now_iso = datetime.now(timezone.utc).isoformat()
        with self.store.connect(immediate=True) as conn:
            acct = conn.execute(
                "SELECT cash_balance_usd FROM sim_accounts WHERE user_id = ?",
                (uid,),
            ).fetchone()
            if acct is None:
                raise SimulatorError(f"Chưa khởi tạo tài khoản tiền ảo cho user '{uid}'.")
            cash = float(acct["cash_balance_usd"])
            if stake > cash + 1e-8:
                raise InsufficientBalanceError(
                    f"Số dư tiền ảo không đủ (${cash:,.2f} < ${stake:,.2f})."
                )
            new_cash = round(cash - stake, 6)
            if new_cash < 0:
                new_cash = 0.0

            cur = conn.execute(
                """
                INSERT INTO sim_predictions (
                    user_id, ticker, direction, horizon_code, market_mode, data_status,
                    entry_price, entry_time_utc, expires_at_utc, stake_usd, reward_rate,
                    draw_threshold_pct, status, locked, note
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'OPEN', 1, ?)
                """,
                (
                    uid, sym, dir_code, horizon, str(market_mode), str(data_status),
                    entry_px, entry_iso, exp_iso, stake, r_rate, d_thresh, str(note).strip(),
                ),
            )
            pred_id = int(cur.lastrowid)
            conn.execute(
                "UPDATE sim_accounts SET cash_balance_usd = ?, updated_at_utc = ? WHERE user_id = ?",
                (new_cash, now_iso, uid),
            )
            conn.execute(
                """
                INSERT INTO sim_cash_ledger (
                    user_id, prediction_id, movement_type, amount_usd, balance_after_usd, note, created_at_utc
                ) VALUES (?, ?, 'STAKE_RESERVE', ?, ?, ?, ?)
                """,
                (uid, pred_id, -stake, new_cash, f"Đặt dự đoán {dir_code} {sym} ({horizon})", now_iso),
            )
            row = conn.execute("SELECT * FROM sim_predictions WHERE prediction_id = ?", (pred_id,)).fetchone()
        logger.info("Placed prediction #%d user=%s %s %s stake=$%.2f @ %.2f", pred_id, uid, dir_code, sym, stake, entry_px)
        return dict(row)

    def modify_prediction(self, prediction_id: int, *, user_id: str, **_: Any) -> None:
        """Confirmed predictions are strictly immutable."""
        with self.store.connect() as conn:
            row = conn.execute(
                "SELECT user_id FROM sim_predictions WHERE prediction_id = ?",
                (int(prediction_id),),
            ).fetchone()
        if row is not None and str(row["user_id"]) != str(user_id):
            raise AccountIsolationError("Không có quyền truy cập dự đoán của tài khoản khác.")
        raise PredictionLockedError("Dự đoán đã được xác nhận và khóa; không thể chỉnh sửa.")


class SettlementService:
    """Atomic, idempotent settlement engine preventing double payout & handling missing API data."""

    def __init__(self, store: SimulatorStore):
        self.store = store

    def settle_prediction(
        self,
        prediction_id: int,
        *,
        user_id: str | None = None,
        settlement_price: float | None,
        settlement_time_utc: datetime | str | None = None,
        settlement_status: str = "HISTORICAL",
        force_before_expiry: bool = False,
    ) -> dict[str, Any]:
        """Settle one due prediction atomically. Marks WAITING_DATA if settlement price is unavailable."""
        now_iso = _ensure_utc_iso(settlement_time_utc)
        now_ts = pd.Timestamp(now_iso)

        with self.store.connect(immediate=True) as conn:
            row = conn.execute(
                "SELECT * FROM sim_predictions WHERE prediction_id = ?",
                (int(prediction_id),),
            ).fetchone()
            if row is None:
                raise SimulatorError(f"Không tìm thấy dự đoán #{prediction_id}.")
            if user_id is not None and str(row["user_id"]) != str(user_id):
                raise AccountIsolationError("Không được phép quyết toán dự đoán của tài khoản khác.")

            status = str(row["status"])
            if status in FINAL_STATES:
                raise DoubleSettlementError(
                    f"Dự đoán #{prediction_id} đã được quyết toán ({status}); không thể xử lý lần hai."
                )

            exp_ts = pd.Timestamp(_ensure_utc_iso(row["expires_at_utc"]))
            if not force_before_expiry and now_ts < exp_ts:
                return dict(row)

            clean_status = str(settlement_status or "UNAVAILABLE").upper()
            if (
                settlement_price is None
                or float(settlement_price) <= 0
                or clean_status in {"UNAVAILABLE", "DISCONNECTED", "STALE_WAITING_DATA"}
            ):
                conn.execute(
                    """
                    UPDATE sim_predictions
                    SET status = 'WAITING_DATA',
                        settlement_status = ?,
                        settled_at_utc = ?
                    WHERE prediction_id = ? AND status IN ('OPEN', 'WAITING_DATA')
                    """,
                    (clean_status, now_iso, int(prediction_id)),
                )
                updated = conn.execute(
                    "SELECT * FROM sim_predictions WHERE prediction_id = ?",
                    (int(prediction_id),),
                ).fetchone()
                return dict(updated)

            entry_px = float(row["entry_price"])
            exit_px = float(settlement_price)
            stake = float(row["stake_usd"])
            reward_rate = float(row["reward_rate"])
            draw_thresh = float(row["draw_threshold_pct"])
            direction = str(row["direction"])
            owner_uid = str(row["user_id"])

            pct_change = (exit_px - entry_px) / entry_px
            if abs(pct_change) <= draw_thresh + 1e-12:
                outcome = "DRAW"
                payout = stake
                net_pnl = 0.0
                win_inc, loss_inc, draw_inc = 0, 0, 1
                won_add, lost_add = 0.0, 0.0
            elif (direction == "UP" and exit_px > entry_px) or (direction == "DOWN" and exit_px < entry_px):
                outcome = "WIN"
                profit = round(stake * reward_rate, 6)
                payout = round(stake + profit, 6)
                net_pnl = profit
                win_inc, loss_inc, draw_inc = 1, 0, 0
                won_add, lost_add = profit, 0.0
            else:
                outcome = "LOSS"
                payout = 0.0
                net_pnl = -stake
                win_inc, loss_inc, draw_inc = 0, 1, 0
                won_add, lost_add = 0.0, stake

            cur = conn.execute(
                """
                UPDATE sim_predictions
                SET status = ?,
                    settlement_price = ?,
                    settlement_time_utc = ?,
                    settlement_status = ?,
                    payout_usd = ?,
                    net_pnl_usd = ?,
                    settled_at_utc = ?
                WHERE prediction_id = ? AND status IN ('OPEN', 'WAITING_DATA')
                """,
                (outcome, exit_px, now_iso, clean_status, payout, net_pnl, now_iso, int(prediction_id)),
            )
            if cur.rowcount != 1:
                raise DoubleSettlementError(f"Dự đoán #{prediction_id} đã được quyết toán trước đó.")

            acct = conn.execute(
                "SELECT cash_balance_usd FROM sim_accounts WHERE user_id = ?",
                (owner_uid,),
            ).fetchone()
            new_cash = round(float(acct["cash_balance_usd"]) + payout, 6)
            conn.execute(
                """
                UPDATE sim_accounts
                SET cash_balance_usd = ?,
                    total_won_usd = total_won_usd + ?,
                    total_lost_usd = total_lost_usd + ?,
                    total_predictions = total_predictions + 1,
                    wins = wins + ?,
                    losses = losses + ?,
                    draws = draws + ?,
                    updated_at_utc = ?
                WHERE user_id = ?
                """,
                (new_cash, won_add, lost_add, win_inc, loss_inc, draw_inc, now_iso, owner_uid),
            )
            if payout > 0:
                conn.execute(
                    """
                    INSERT INTO sim_cash_ledger (
                        user_id, prediction_id, movement_type, amount_usd, balance_after_usd, note, created_at_utc
                    ) VALUES (?, ?, 'SETTLEMENT_PAYOUT', ?, ?, ?, ?)
                    """,
                    (
                        owner_uid,
                        int(prediction_id),
                        payout,
                        new_cash,
                        f"Quyết toán #{prediction_id} ({outcome}: {entry_px:,.2f} -> {exit_px:,.2f})",
                        now_iso,
                    ),
                )
            final_row = conn.execute(
                "SELECT * FROM sim_predictions WHERE prediction_id = ?",
                (int(prediction_id),),
            ).fetchone()
        logger.info("Settled prediction #%d -> %s (payout=$%.2f, pnl=$%.2f)", prediction_id, outcome, payout, net_pnl)
        return dict(final_row)

    def settle_due_predictions(
        self,
        provider: Any,
        *,
        user_id: str | None = None,
        now: datetime | str | None = None,
    ) -> list[dict[str, Any]]:
        """Evaluate all due OPEN/WAITING_DATA predictions cleanly."""
        now_iso = _ensure_utc_iso(now)
        query = "SELECT * FROM sim_predictions WHERE status IN ('OPEN', 'WAITING_DATA') AND expires_at_utc <= ?"
        params: list[Any] = [now_iso]
        if user_id is not None:
            query += " AND user_id = ?"
            params.append(str(user_id))
        query += " ORDER BY prediction_id ASC"

        with self.store.connect() as conn:
            due = conn.execute(query, params).fetchall()

        results: list[dict[str, Any]] = []
        for row in due:
            px, upd_iso, st_status = provider.get_valid_settlement_price(
                str(row["ticker"]),
                market_mode=str(row["market_mode"]),
                min_timestamp_utc=str(row["entry_time_utc"]),
            )
            results.append(
                self.settle_prediction(
                    int(row["prediction_id"]),
                    user_id=str(row["user_id"]),
                    settlement_price=px,
                    settlement_time_utc=upd_iso or now_iso,
                    settlement_status=st_status,
                )
            )
        return results


class TradingHistoryRepository:
    """Isolated per-user prediction/ledger queries, daily/weekly stats, and fair demo leaderboard."""

    def __init__(self, store: SimulatorStore):
        self.store = store

    def get_prediction(self, prediction_id: int, *, user_id: str) -> dict[str, Any]:
        with self.store.connect() as conn:
            row = conn.execute(
                "SELECT * FROM sim_predictions WHERE prediction_id = ?",
                (int(prediction_id),),
            ).fetchone()
        if row is None:
            raise SimulatorError(f"Không tìm thấy dự đoán #{prediction_id}.")
        if str(row["user_id"]) != str(user_id):
            raise AccountIsolationError("Không được phép xem dự đoán thuộc tài khoản khác.")
        return dict(row)

    def list_user_predictions(
        self,
        user_id: str,
        *,
        status: str | None = None,
        limit: int = 200,
    ) -> pd.DataFrame:
        uid = str(user_id).strip()
        sql = "SELECT * FROM sim_predictions WHERE user_id = ?"
        params: list[Any] = [uid]
        if status:
            sql += " AND status = ?"
            params.append(str(status).upper())
        sql += " ORDER BY prediction_id DESC LIMIT ?"
        params.append(int(limit))
        with self.store.connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        if not rows:
            return pd.DataFrame(
                columns=[
                    "prediction_id", "user_id", "ticker", "direction", "horizon_code",
                    "market_mode", "data_status", "entry_price", "entry_time_utc",
                    "expires_at_utc", "stake_usd", "reward_rate", "status",
                    "settlement_price", "net_pnl_usd", "payout_usd",
                ]
            )
        return pd.DataFrame([dict(r) for r in rows])

    def list_cash_ledger(self, user_id: str, *, limit: int = 100) -> pd.DataFrame:
        uid = str(user_id).strip()
        with self.store.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM sim_cash_ledger WHERE user_id = ? ORDER BY ledger_id DESC LIMIT ?",
                (uid, int(limit)),
            ).fetchall()
        if not rows:
            return pd.DataFrame(
                columns=["ledger_id", "user_id", "prediction_id", "movement_type", "amount_usd", "balance_after_usd", "note", "created_at_utc"]
            )
        return pd.DataFrame([dict(r) for r in rows])

    def performance_by_period(self, user_id: str, *, freq: str = "day") -> pd.DataFrame:
        """Aggregate settled predictions by day or ISO week for one isolated user."""
        df = self.list_user_predictions(user_id, limit=2000)
        if df.empty:
            return pd.DataFrame(columns=["Kỳ", "Số lượt", "Thắng", "Thua", "Hòa", "Tỷ lệ đúng (%)", "Lãi/Lỗ (USD)"])
        settled = df[df["status"].isin(FINAL_STATES)].copy()
        if settled.empty:
            return pd.DataFrame(columns=["Kỳ", "Số lượt", "Thắng", "Thua", "Hòa", "Tỷ lệ đúng (%)", "Lãi/Lỗ (USD)"])

        ts = pd.to_datetime(settled["settled_at_utc"].fillna(settled["entry_time_utc"]), errors="coerce", utc=True)
        local_ts = ts.dt.tz_convert("Asia/Ho_Chi_Minh")
        if freq == "week":
            iso = local_ts.dt.isocalendar()
            settled["Kỳ"] = iso["year"].astype(str) + "-W" + iso["week"].astype(str).str.zfill(2)
        else:
            settled["Kỳ"] = local_ts.dt.strftime("%Y-%m-%d")

        grouped = settled.groupby("Kỳ", sort=False).agg(
            total=("prediction_id", "count"),
            wins=("status", lambda s: int((s == "WIN").sum())),
            losses=("status", lambda s: int((s == "LOSS").sum())),
            draws=("status", lambda s: int((s == "DRAW").sum())),
            net_pnl=("net_pnl_usd", "sum"),
        ).reset_index()
        decided = (grouped["wins"] + grouped["losses"]).replace(0, pd.NA)
        grouped["win_rate"] = (grouped["wins"] / decided * 100.0).fillna(0.0).round(2)
        grouped = grouped.rename(
            columns={
                "total": "Số lượt",
                "wins": "Thắng",
                "losses": "Thua",
                "draws": "Hòa",
                "win_rate": "Tỷ lệ đúng (%)",
                "net_pnl": "Lãi/Lỗ (USD)",
            }
        )
        return grouped[["Kỳ", "Số lượt", "Thắng", "Thua", "Hòa", "Tỷ lệ đúng (%)", "Lãi/Lỗ (USD)"]]

    def get_leaderboard(self, *, limit: int = 50) -> pd.DataFrame:
        """Multi-user demo leaderboard showing win rate, prediction count, and net P&L together."""
        with self.store.connect() as conn:
            rows = conn.execute(
                """
                SELECT u.user_id, u.full_name, u.account_mode,
                       a.total_predictions, a.wins, a.losses, a.draws,
                       a.total_won_usd, a.total_lost_usd,
                       (a.total_won_usd - a.total_lost_usd) AS net_pnl_usd,
                       a.cash_balance_usd
                FROM sim_accounts a
                JOIN sim_users u ON u.user_id = a.user_id
                ORDER BY net_pnl_usd DESC, a.wins DESC, a.total_predictions DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
        if not rows:
            return pd.DataFrame(
                columns=[
                    "Hạng", "Nhà đầu tư", "Chế độ", "Số lượt", "Thắng", "Thua",
                    "Tỷ lệ đúng (%)", "Lãi/Lỗ ròng (USD)", "Số dư hiện tại (USD)",
                ]
            )
        out = []
        for idx, r in enumerate(rows, start=1):
            decided = int(r["wins"]) + int(r["losses"])
            win_rate = (int(r["wins"]) / decided * 100.0) if decided > 0 else 0.0
            out.append(
                {
                    "Hạng": idx,
                    "Nhà đầu tư": str(r["full_name"]),
                    "Chế độ": str(r["account_mode"]),
                    "Số lượt": int(r["total_predictions"]),
                    "Thắng": int(r["wins"]),
                    "Thua": int(r["losses"]),
                    "Tỷ lệ đúng (%)": round(win_rate, 1),
                    "Lãi/Lỗ ròng (USD)": round(float(r["net_pnl_usd"]), 2),
                    "Số dư hiện tại (USD)": round(float(r["cash_balance_usd"]), 2),
                }
            )
        return pd.DataFrame(out)
