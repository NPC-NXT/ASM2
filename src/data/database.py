"""SQLite persistence layer for Model Registry, Paper Trading portfolio, and signal logs.

Zero external database dependencies; uses Python stdlib sqlite3 in WAL mode.
Never modifies data/raw or data/processed source files.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from typing import Any, Iterator

import pandas as pd

from src.logging_utils import get_logger

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "hose_analytics.db"
DEFAULT_INITIAL_CASH_VND = 100_000_000.0
HOSE_LOT_SIZE = 100

logger = get_logger("hose_analytics.db")


class PaperTradingError(ValueError):
    """Domain validation error for simulated paper trading orders."""


class AnalyticsDB:
    """Thread-safe SQLite store for experiments and simulated HOSE paper trading."""

    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS model_runs (
                    run_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at_utc TEXT NOT NULL,
                    task TEXT NOT NULL,
                    best_model TEXT NOT NULL,
                    selection_metric TEXT NOT NULL,
                    calibrated INTEGER NOT NULL DEFAULT 0,
                    train_rows INTEGER NOT NULL,
                    test_rows INTEGER NOT NULL,
                    test_start TEXT NOT NULL,
                    best_val_score REAL,
                    best_test_score REAL,
                    metrics_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS paper_signals (
                    signal_date TEXT NOT NULL,
                    ticker TEXT NOT NULL,
                    model TEXT NOT NULL,
                    signal INTEGER NOT NULL,
                    probability_up REAL,
                    logged_at_utc TEXT NOT NULL,
                    PRIMARY KEY (signal_date, ticker, model)
                );

                CREATE TABLE IF NOT EXISTS paper_account (
                    account_id INTEGER PRIMARY KEY CHECK (account_id = 1),
                    initial_cash_vnd REAL NOT NULL,
                    cash_vnd REAL NOT NULL,
                    updated_at_utc TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS paper_orders (
                    order_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at_utc TEXT NOT NULL,
                    trade_date TEXT NOT NULL,
                    ticker TEXT NOT NULL,
                    side TEXT NOT NULL CHECK (side IN ('BUY', 'SELL')),
                    quantity INTEGER NOT NULL CHECK (quantity > 0),
                    exec_price_vnd REAL NOT NULL CHECK (exec_price_vnd > 0),
                    gross_value_vnd REAL NOT NULL,
                    fee_vnd REAL NOT NULL,
                    tax_vnd REAL NOT NULL,
                    net_cash_delta_vnd REAL NOT NULL,
                    note TEXT
                );

                CREATE TABLE IF NOT EXISTS paper_cash_movements (
                    movement_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at_utc TEXT NOT NULL,
                    movement_type TEXT NOT NULL CHECK (movement_type IN ('DEPOSIT')),
                    amount_vnd REAL NOT NULL CHECK (amount_vnd > 0),
                    note TEXT
                );

                CREATE INDEX IF NOT EXISTS idx_paper_orders_ticker
                    ON paper_orders (ticker, trade_date);
                CREATE INDEX IF NOT EXISTS idx_model_runs_task
                    ON model_runs (task, created_at_utc DESC);
                """
            )
            existing = conn.execute("SELECT account_id FROM paper_account WHERE account_id = 1").fetchone()
            if existing is None:
                now = datetime.now(timezone.utc).isoformat()
                conn.execute(
                    "INSERT INTO paper_account (account_id, initial_cash_vnd, cash_vnd, updated_at_utc) VALUES (1, ?, ?, ?)",
                    (DEFAULT_INITIAL_CASH_VND, DEFAULT_INITIAL_CASH_VND, now),
                )

    # ---- Model Registry ----

    def log_model_run(
        self,
        task: str,
        best_model: str,
        selection_metric: str,
        calibrated: bool,
        train_rows: int,
        test_rows: int,
        test_start: str,
        best_val_score: float | None,
        best_test_score: float | None,
        metrics: pd.DataFrame,
    ) -> int:
        now = datetime.now(timezone.utc).isoformat()
        payload = metrics.to_dict(orient="records")
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO model_runs (
                    created_at_utc, task, best_model, selection_metric, calibrated,
                    train_rows, test_rows, test_start, best_val_score, best_test_score, metrics_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now,
                    task,
                    best_model,
                    selection_metric,
                    1 if calibrated else 0,
                    int(train_rows),
                    int(test_rows),
                    str(test_start),
                    None if best_val_score is None or pd.isna(best_val_score) else float(best_val_score),
                    None if best_test_score is None or pd.isna(best_test_score) else float(best_test_score),
                    json.dumps(payload, ensure_ascii=False, default=str),
                ),
            )
            run_id = int(cur.lastrowid)
        logger.info("Logged model run #%d (%s, best=%s)", run_id, task, best_model)
        return run_id

    def list_model_runs(self, task: str | None = None, limit: int = 50) -> pd.DataFrame:
        query = (
            "SELECT run_id, created_at_utc, task, best_model, selection_metric, calibrated, "
            "train_rows, test_rows, test_start, best_val_score, best_test_score "
            "FROM model_runs "
        )
        params: list[Any] = []
        if task:
            query += "WHERE task = ? "
            params.append(task)
        query += "ORDER BY run_id DESC LIMIT ?"
        params.append(int(limit))
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        if not rows:
            return pd.DataFrame(
                columns=[
                    "run_id", "created_at_utc", "task", "best_model", "selection_metric",
                    "calibrated", "train_rows", "test_rows", "test_start",
                    "best_val_score", "best_test_score",
                ]
            )
        df = pd.DataFrame([dict(r) for r in rows])
        df["calibrated"] = df["calibrated"].astype(bool)
        return df

    # ---- Signal Journal ----

    def upsert_signals(self, signals: pd.DataFrame, default_model: str = "Unknown") -> int:
        required = {"Date", "Ticker", "Signal", "Probability_Up"}
        missing = required - set(signals.columns)
        if missing:
            raise ValueError(f"Thiếu cột tín hiệu: {', '.join(sorted(missing))}")
        now = datetime.now(timezone.utc).isoformat()
        rows = []
        for row in signals.itertuples(index=False):
            dt = pd.Timestamp(row.Date).strftime("%Y-%m-%d")
            ticker = str(row.Ticker).strip().upper()
            model = str(getattr(row, "Model", default_model) or default_model)
            sig = int(row.Signal)
            prob = None if pd.isna(row.Probability_Up) else float(row.Probability_Up)
            rows.append((dt, ticker, model, sig, prob, now))
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO paper_signals (signal_date, ticker, model, signal, probability_up, logged_at_utc)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(signal_date, ticker, model) DO UPDATE SET
                    signal = excluded.signal,
                    probability_up = excluded.probability_up,
                    logged_at_utc = excluded.logged_at_utc
                """,
                rows,
            )
            total = conn.execute("SELECT COUNT(*) FROM paper_signals").fetchone()[0]
        return int(total)

    def list_signals(self, limit: int = 300) -> pd.DataFrame:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT signal_date AS Date, ticker AS Ticker, model AS Model,
                       signal AS Signal, probability_up AS Probability_Up, logged_at_utc AS Logged_At_UTC
                FROM paper_signals
                ORDER BY signal_date DESC, ticker ASC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
        if not rows:
            return pd.DataFrame(columns=["Date", "Ticker", "Model", "Signal", "Probability_Up", "Logged_At_UTC"])
        return pd.DataFrame([dict(r) for r in rows])

    # ---- Paper Trading Account & Portfolio ----

    def get_account(self) -> dict[str, Any]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT initial_cash_vnd, cash_vnd, updated_at_utc FROM paper_account WHERE account_id = 1"
            ).fetchone()
        return dict(row)

    def deposit_virtual_cash(self, amount_vnd: float, note: str = "") -> dict[str, Any]:
        """Add simulated capital only; adjusts the return baseline to avoid fake P&L."""
        amount = float(amount_vnd)
        if not (amount > 0 and amount <= 10_000_000_000):
            raise PaperTradingError("Số vốn ảo nạp thêm phải lớn hơn 0 và không vượt 10 tỷ VND/lần.")
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            row = conn.execute("SELECT cash_vnd, initial_cash_vnd FROM paper_account WHERE account_id = 1").fetchone()
            if row is None:
                raise PaperTradingError("Không tìm thấy tài khoản Paper Trading.")
            conn.execute(
                "UPDATE paper_account SET cash_vnd = ?, initial_cash_vnd = ?, updated_at_utc = ? WHERE account_id = 1",
                (float(row["cash_vnd"]) + amount, float(row["initial_cash_vnd"]) + amount, now),
            )
            cur = conn.execute(
                "INSERT INTO paper_cash_movements (created_at_utc, movement_type, amount_vnd, note) VALUES (?, 'DEPOSIT', ?, ?)",
                (now, amount, str(note).strip()),
            )
            movement_id = int(cur.lastrowid)
        logger.info("Paper account virtual deposit %.0f VND", amount)
        return {"movement_id": movement_id, "amount_vnd": amount, "cash_after_vnd": float(row["cash_vnd"]) + amount}

    def list_cash_movements(self, limit: int = 100) -> pd.DataFrame:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT movement_id, created_at_utc, movement_type, amount_vnd, note FROM paper_cash_movements ORDER BY movement_id DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
        return pd.DataFrame([dict(r) for r in rows])

    def reset_account(self, initial_cash_vnd: float = DEFAULT_INITIAL_CASH_VND) -> None:
        if initial_cash_vnd <= 0:
            raise PaperTradingError("Vốn khởi tạo phải lớn hơn 0.")
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute("DELETE FROM paper_orders")
            conn.execute("DELETE FROM paper_cash_movements")
            conn.execute(
                "UPDATE paper_account SET initial_cash_vnd = ?, cash_vnd = ?, updated_at_utc = ? WHERE account_id = 1",
                (float(initial_cash_vnd), float(initial_cash_vnd), now),
            )
        logger.info("Reset paper trading account to %.0f VND", initial_cash_vnd)

    def get_orders(self, limit: int = 200) -> pd.DataFrame:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT order_id, created_at_utc, trade_date, ticker, side, quantity,
                       exec_price_vnd, gross_value_vnd, fee_vnd, tax_vnd, net_cash_delta_vnd, note
                FROM paper_orders
                ORDER BY order_id DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
        if not rows:
            return pd.DataFrame(
                columns=[
                    "order_id", "created_at_utc", "trade_date", "ticker", "side", "quantity",
                    "exec_price_vnd", "gross_value_vnd", "fee_vnd", "tax_vnd", "net_cash_delta_vnd", "note",
                ]
            )
        return pd.DataFrame([dict(r) for r in rows])

    def compute_positions(
        self, latest_prices_vnd: dict[str, float] | None = None
    ) -> tuple[pd.DataFrame, dict[str, float]]:
        """Reconstruct open positions, average cost, realized & unrealized P&L from order ledger."""
        account = self.get_account()
        with self._connect() as conn:
            orders = conn.execute(
                "SELECT trade_date, ticker, side, quantity, exec_price_vnd, fee_vnd, tax_vnd "
                "FROM paper_orders ORDER BY order_id ASC"
            ).fetchall()

        holdings: dict[str, dict[str, float]] = {}
        realized_pnl = 0.0
        for o in orders:
            t = str(o["ticker"])
            qty = int(o["quantity"])
            px = float(o["exec_price_vnd"])
            fee = float(o["fee_vnd"])
            tax = float(o["tax_vnd"])
            pos = holdings.setdefault(t, {"qty": 0, "cost_basis": 0.0})
            if o["side"] == "BUY":
                pos["qty"] += qty
                pos["cost_basis"] += qty * px + fee
            else:
                if pos["qty"] > 0:
                    avg_cost = pos["cost_basis"] / pos["qty"]
                    sell_qty = min(qty, pos["qty"])
                    proceeds = sell_qty * px - fee - tax
                    realized_pnl += proceeds - avg_cost * sell_qty
                    pos["qty"] -= sell_qty
                    pos["cost_basis"] = avg_cost * pos["qty"]

        price_map = latest_prices_vnd or {}
        rows = []
        equity_value = 0.0
        unrealized_pnl = 0.0
        for ticker, pos in sorted(holdings.items()):
            qty = int(pos["qty"])
            if qty <= 0:
                continue
            avg_cost = pos["cost_basis"] / qty
            mkt_price = float(price_map.get(ticker, avg_cost))
            mkt_val = qty * mkt_price
            u_pnl = mkt_val - pos["cost_basis"]
            u_pct = (u_pnl / pos["cost_basis"]) if pos["cost_basis"] > 0 else 0.0
            equity_value += mkt_val
            unrealized_pnl += u_pnl
            rows.append({
                "Ticker": ticker,
                "Khối lượng": qty,
                "Giá vốn TB (VND)": round(avg_cost, 1),
                "Giá thị trường (VND)": round(mkt_price, 1),
                "Giá trị thị trường (VND)": round(mkt_val, 0),
                "Lãi/Lỗ chưa chốt (VND)": round(u_pnl, 0),
                "Tỷ suất (%)": round(u_pct * 100.0, 2),
            })

        positions_df = pd.DataFrame(rows)
        cash = float(account["cash_vnd"])
        initial = float(account["initial_cash_vnd"])
        nav = cash + equity_value
        summary = {
            "initial_cash_vnd": initial,
            "cash_vnd": cash,
            "equity_value_vnd": equity_value,
            "nav_vnd": nav,
            "total_pnl_vnd": nav - initial,
            "total_return_pct": ((nav / initial) - 1.0) if initial > 0 else 0.0,
            "realized_pnl_vnd": realized_pnl,
            "unrealized_pnl_vnd": unrealized_pnl,
            "open_positions": len(rows),
        }
        return positions_df, summary

    def place_order(
        self,
        ticker: str,
        side: str,
        quantity: int,
        exec_price_vnd: float,
        trade_date: str,
        fee_bps: float = 15.0,
        sell_tax_bps: float = 10.0,
        note: str = "",
    ) -> dict[str, Any]:
        """Validate HOSE lot rules (100 shares), cash/holdings, and record simulated order."""
        sym = str(ticker).strip().upper()
        order_side = str(side).strip().upper()
        if not sym:
            raise PaperTradingError("Mã cổ phiếu không được để trống.")
        if order_side not in {"BUY", "SELL"}:
            raise PaperTradingError("Loại lệnh phải là BUY hoặc SELL.")
        if quantity <= 0 or quantity % HOSE_LOT_SIZE != 0:
            raise PaperTradingError(f"Khối lượng sàn HOSE phải là bội số dương của lô {HOSE_LOT_SIZE} cổ phiếu.")
        if exec_price_vnd <= 0:
            raise PaperTradingError("Giá khớp phải lớn hơn 0.")

        gross = float(quantity) * float(exec_price_vnd)
        fee = gross * (float(fee_bps) / 10000.0)
        tax = gross * (float(sell_tax_bps) / 10000.0) if order_side == "SELL" else 0.0

        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            acct_row = conn.execute(
                "SELECT cash_vnd FROM paper_account WHERE account_id = 1"
            ).fetchone()
            if acct_row is None:
                raise PaperTradingError("Không tìm thấy tài khoản Paper Trading.")
            cash = float(acct_row["cash_vnd"])

            if order_side == "BUY":
                required_cash = gross + fee
                if required_cash > cash + 1e-6:
                    raise PaperTradingError(
                        f"Không đủ tiền mặt (cần {required_cash:,.0f} VND, hiện có {cash:,.0f} VND)."
                    )
                net_delta = -required_cash
            else:
                held_row = conn.execute(
                    """
                    SELECT COALESCE(SUM(CASE WHEN side = 'BUY' THEN quantity ELSE -quantity END), 0) AS held
                    FROM paper_orders WHERE ticker = ?
                    """,
                    (sym,),
                ).fetchone()
                held = int(held_row["held"]) if held_row is not None else 0
                if quantity > held:
                    raise PaperTradingError(
                        f"Không đủ cổ phiếu {sym} để bán (muốn bán {quantity:,}, đang giữ {held:,})."
                    )
                net_delta = gross - fee - tax

            cur = conn.execute(
                """
                INSERT INTO paper_orders (
                    created_at_utc, trade_date, ticker, side, quantity,
                    exec_price_vnd, gross_value_vnd, fee_vnd, tax_vnd, net_cash_delta_vnd, note
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now, str(trade_date), sym, order_side, int(quantity),
                    float(exec_price_vnd), gross, fee, tax, net_delta, str(note).strip(),
                ),
            )
            order_id = int(cur.lastrowid)
            new_cash = cash + net_delta
            conn.execute(
                "UPDATE paper_account SET cash_vnd = ?, updated_at_utc = ? WHERE account_id = 1",
                (new_cash, now),
            )
        logger.info(
            "Paper order #%d: %s %d %s @ %.1f VND (fee=%.0f, tax=%.0f)",
            order_id, order_side, quantity, sym, exec_price_vnd, fee, tax,
        )
        return {
            "order_id": order_id,
            "ticker": sym,
            "side": order_side,
            "quantity": int(quantity),
            "exec_price_vnd": float(exec_price_vnd),
            "gross_value_vnd": gross,
            "fee_vnd": fee,
            "tax_vnd": tax,
            "net_cash_delta_vnd": net_delta,
            "cash_after_vnd": new_cash,
        }
