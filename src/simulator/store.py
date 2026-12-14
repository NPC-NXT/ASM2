"""Transactional SQLite persistence for Stock Prediction Simulator accounts, bets, and history."""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import sqlite3
from typing import Iterator

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SIMULATOR_DB = PROJECT_ROOT / "data" / "prediction_simulator.db"
DEFAULT_VIRTUAL_CAPITAL_USD = 10_000.0


class SimulatorError(ValueError):
    """Base domain error for Stock Prediction Simulator."""


class InsufficientBalanceError(SimulatorError):
    """Raised when virtual cash balance is insufficient for the requested stake."""


class PredictionLockedError(SimulatorError):
    """Raised on any attempt to modify a confirmed prediction."""


class DoubleSettlementError(SimulatorError):
    """Raised when attempting to settle an already-settled prediction."""


class AccountIsolationError(SimulatorError):
    """Raised when a user tries to access or mutate another user's simulator data."""


class FutureDataError(SimulatorError):
    """Raised when placement price timestamp exceeds prediction placement time."""


class SimulatorStore:
    """Thread-safe SQLite storage with WAL mode and strict foreign keys."""

    def __init__(self, db_path: str | Path = DEFAULT_SIMULATOR_DB):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def connect(self, *, immediate: bool = False) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0, isolation_level=None if immediate else "")
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        if immediate:
            conn.execute("BEGIN IMMEDIATE")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self.connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS sim_users (
                    user_id TEXT PRIMARY KEY,
                    username TEXT NOT NULL,
                    full_name TEXT NOT NULL,
                    email TEXT NOT NULL DEFAULT '',
                    account_mode TEXT NOT NULL DEFAULT 'DEMO',
                    created_at_utc TEXT NOT NULL,
                    updated_at_utc TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS sim_accounts (
                    user_id TEXT PRIMARY KEY REFERENCES sim_users(user_id) ON DELETE CASCADE,
                    initial_capital_usd REAL NOT NULL CHECK (initial_capital_usd >= 0),
                    cash_balance_usd REAL NOT NULL CHECK (cash_balance_usd >= 0),
                    total_topped_up_usd REAL NOT NULL DEFAULT 0 CHECK (total_topped_up_usd >= 0),
                    total_won_usd REAL NOT NULL DEFAULT 0 CHECK (total_won_usd >= 0),
                    total_lost_usd REAL NOT NULL DEFAULT 0 CHECK (total_lost_usd >= 0),
                    total_predictions INTEGER NOT NULL DEFAULT 0 CHECK (total_predictions >= 0),
                    wins INTEGER NOT NULL DEFAULT 0 CHECK (wins >= 0),
                    losses INTEGER NOT NULL DEFAULT 0 CHECK (losses >= 0),
                    draws INTEGER NOT NULL DEFAULT 0 CHECK (draws >= 0),
                    created_at_utc TEXT NOT NULL,
                    updated_at_utc TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS sim_predictions (
                    prediction_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL REFERENCES sim_users(user_id) ON DELETE CASCADE,
                    ticker TEXT NOT NULL,
                    direction TEXT NOT NULL CHECK (direction IN ('UP', 'DOWN')),
                    horizon_code TEXT NOT NULL CHECK (horizon_code IN ('30s', '1m', '5m', '15m', '30m', 'EOD')),
                    market_mode TEXT NOT NULL CHECK (market_mode IN ('REAL_MARKET_DATA', 'SIMULATED_MARKET')),
                    data_status TEXT NOT NULL,
                    entry_price REAL NOT NULL CHECK (entry_price > 0),
                    entry_time_utc TEXT NOT NULL,
                    expires_at_utc TEXT NOT NULL,
                    stake_usd REAL NOT NULL CHECK (stake_usd > 0),
                    reward_rate REAL NOT NULL CHECK (reward_rate > 0),
                    draw_threshold_pct REAL NOT NULL DEFAULT 0 CHECK (draw_threshold_pct >= 0),
                    status TEXT NOT NULL CHECK (status IN ('OPEN', 'WAITING_DATA', 'WIN', 'LOSS', 'DRAW')),
                    locked INTEGER NOT NULL DEFAULT 1 CHECK (locked = 1),
                    settlement_price REAL,
                    settlement_time_utc TEXT,
                    settlement_status TEXT,
                    payout_usd REAL,
                    net_pnl_usd REAL,
                    settled_at_utc TEXT,
                    note TEXT NOT NULL DEFAULT ''
                );

                CREATE TABLE IF NOT EXISTS sim_cash_ledger (
                    ledger_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL REFERENCES sim_users(user_id) ON DELETE CASCADE,
                    prediction_id INTEGER REFERENCES sim_predictions(prediction_id),
                    movement_type TEXT NOT NULL CHECK (
                        movement_type IN ('INITIAL_GRANT', 'VIRTUAL_TOPUP', 'STAKE_RESERVE', 'SETTLEMENT_PAYOUT')
                    ),
                    amount_usd REAL NOT NULL,
                    balance_after_usd REAL NOT NULL CHECK (balance_after_usd >= 0),
                    note TEXT NOT NULL DEFAULT '',
                    created_at_utc TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_sim_predictions_user_time
                    ON sim_predictions (user_id, entry_time_utc DESC);
                CREATE INDEX IF NOT EXISTS idx_sim_predictions_status
                    ON sim_predictions (status, expires_at_utc);
                CREATE INDEX IF NOT EXISTS idx_sim_cash_user
                    ON sim_cash_ledger (user_id, ledger_id DESC);
                """
            )
            row = conn.execute(
                "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'sim_predictions'"
            ).fetchone()
            ddl = str(row["sql"]) if row and row["sql"] else ""
            needs_horizon_migration = "'30s'" not in ddl

        if needs_horizon_migration:
            mig = sqlite3.connect(str(self.db_path), timeout=15.0, isolation_level=None)
            try:
                mig.execute("PRAGMA foreign_keys = OFF;")
                mig.execute("BEGIN IMMEDIATE;")
                mig.execute("DROP TABLE IF EXISTS sim_predictions_new;")
                mig.execute(
                    """
                    CREATE TABLE sim_predictions_new (
                        prediction_id INTEGER PRIMARY KEY AUTOINCREMENT,
                        user_id TEXT NOT NULL REFERENCES sim_users(user_id) ON DELETE CASCADE,
                        ticker TEXT NOT NULL,
                        direction TEXT NOT NULL CHECK (direction IN ('UP', 'DOWN')),
                        horizon_code TEXT NOT NULL CHECK (horizon_code IN ('30s', '1m', '5m', '15m', '30m', 'EOD')),
                        market_mode TEXT NOT NULL CHECK (market_mode IN ('REAL_MARKET_DATA', 'SIMULATED_MARKET')),
                        data_status TEXT NOT NULL,
                        entry_price REAL NOT NULL CHECK (entry_price > 0),
                        entry_time_utc TEXT NOT NULL,
                        expires_at_utc TEXT NOT NULL,
                        stake_usd REAL NOT NULL CHECK (stake_usd > 0),
                        reward_rate REAL NOT NULL CHECK (reward_rate > 0),
                        draw_threshold_pct REAL NOT NULL DEFAULT 0 CHECK (draw_threshold_pct >= 0),
                        status TEXT NOT NULL CHECK (status IN ('OPEN', 'WAITING_DATA', 'WIN', 'LOSS', 'DRAW')),
                        locked INTEGER NOT NULL DEFAULT 1 CHECK (locked = 1),
                        settlement_price REAL,
                        settlement_time_utc TEXT,
                        settlement_status TEXT,
                        payout_usd REAL,
                        net_pnl_usd REAL,
                        settled_at_utc TEXT,
                        note TEXT NOT NULL DEFAULT ''
                    )
                    """
                )
                mig.execute("INSERT INTO sim_predictions_new SELECT * FROM sim_predictions;")
                mig.execute("DROP TABLE sim_predictions;")
                mig.execute("ALTER TABLE sim_predictions_new RENAME TO sim_predictions;")
                mig.execute(
                    "CREATE INDEX IF NOT EXISTS idx_sim_predictions_user_time ON sim_predictions (user_id, entry_time_utc DESC);"
                )
                mig.execute(
                    "CREATE INDEX IF NOT EXISTS idx_sim_predictions_status ON sim_predictions (status, expires_at_utc);"
                )
                mig.execute("COMMIT;")
            except Exception:
                mig.execute("ROLLBACK;")
                raise
            finally:
                mig.execute("PRAGMA foreign_keys = ON;")
                mig.close()
