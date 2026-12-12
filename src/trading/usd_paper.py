"""USD-denominated paper trading sandbox. All quotes are explicitly simulated demo prices."""
from __future__ import annotations
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import sqlite3
from typing import Any, Iterator

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DB_PATH = PROJECT_ROOT / "data" / "paper_trading" / "usd_paper.db"
INITIAL_CASH_USD = 100_000.0
# Illustrative seed prices only. These are NOT live market quotes.
DEMO_QUOTES = {
    "AAPL": 225.00, "MSFT": 425.00, "NVDA": 145.00, "AMZN": 215.00,
    "GOOGL": 175.00, "META": 625.00, "TSLA": 340.00, "AMD": 125.00,
    "JPM": 250.00, "KO": 70.00,
}


class USDTradingError(ValueError):
    pass


class USDPaperTrading:
    def __init__(self, db_path: str | Path = DB_PATH):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        con = sqlite3.connect(str(self.db_path), timeout=15)
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA foreign_keys=ON")
        try:
            yield con
            con.commit()
        except Exception:
            con.rollback()
            raise
        finally:
            con.close()

    def _init(self):
        with self._connect() as con:
            con.executescript("""
            CREATE TABLE IF NOT EXISTS account(
                id INTEGER PRIMARY KEY CHECK(id=1),
                cash REAL NOT NULL, initial_capital REAL NOT NULL,
                created_at TEXT NOT NULL, updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS quotes(
                ticker TEXT PRIMARY KEY, price REAL NOT NULL, updated_at TEXT NOT NULL,
                quote_type TEXT NOT NULL DEFAULT 'SIMULATED_DEMO'
            );
            CREATE TABLE IF NOT EXISTS orders(
                id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL,
                ticker TEXT NOT NULL, side TEXT NOT NULL CHECK(side IN ('BUY','SELL')),
                quantity REAL NOT NULL CHECK(quantity>0), price REAL NOT NULL,
                gross REAL NOT NULL, fee REAL NOT NULL, cash_delta REAL NOT NULL,
                note TEXT
            );
            """)
            now = datetime.now(timezone.utc).isoformat()
            if not con.execute("SELECT 1 FROM account WHERE id=1").fetchone():
                con.execute("INSERT INTO account VALUES(1,?,?,?,?)",
                            (INITIAL_CASH_USD, INITIAL_CASH_USD, now, now))
            for ticker, price in DEMO_QUOTES.items():
                con.execute("INSERT OR IGNORE INTO quotes VALUES(?,?,?,'SIMULATED_DEMO')",
                            (ticker, price, now))

    def deposit(self, amount: float):
        amount=float(amount)
        if not (0 < amount <= 10_000_000):
            raise USDTradingError("Virtual deposit must be between $0.01 and $10,000,000.")
        now=datetime.now(timezone.utc).isoformat()
        with self._connect() as con:
            con.execute("UPDATE account SET cash=cash+?, initial_capital=initial_capital+?, updated_at=? WHERE id=1",
                        (amount, amount, now))
        return self.summary()

    def quotes(self):
        with self._connect() as con:
            return [dict(r) for r in con.execute("SELECT * FROM quotes ORDER BY ticker")]

    def update_demo_quote(self, ticker: str, price: float):
        ticker=ticker.upper().strip()
        if ticker not in DEMO_QUOTES or not (price > 0):
            raise USDTradingError("Unknown demo symbol or invalid price.")
        with self._connect() as con:
            con.execute("UPDATE quotes SET price=?, updated_at=? WHERE ticker=?",
                        (float(price), datetime.now(timezone.utc).isoformat(), ticker))

    def positions(self):
        with self._connect() as con:
            orders = con.execute(
                "SELECT ticker, side, quantity, gross, fee FROM orders ORDER BY id ASC"
            ).fetchall()
            quotes = {r["ticker"]: r["price"] for r in con.execute("SELECT ticker, price FROM quotes")}
        holdings: dict[str, dict[str, float]] = {}
        for o in orders:
            t = str(o["ticker"])
            qty = float(o["quantity"])
            gross = float(o["gross"])
            fee = float(o["fee"])
            pos = holdings.setdefault(t, {"qty": 0.0, "cost_basis": 0.0})
            if o["side"] == "BUY":
                pos["qty"] += qty
                pos["cost_basis"] += gross + fee
            elif pos["qty"] > 0:
                avg_cost = pos["cost_basis"] / pos["qty"]
                sell_qty = min(qty, pos["qty"])
                pos["qty"] -= sell_qty
                pos["cost_basis"] = avg_cost * pos["qty"]
        result = []
        for ticker, pos in sorted(holdings.items()):
            q = pos["qty"]
            if q <= 1e-7:
                continue
            avg = pos["cost_basis"] / q
            cost = pos["cost_basis"]
            px = float(quotes.get(ticker, 0.0))
            result.append({
                "Ticker": ticker,
                "Quantity": q,
                "Average Cost": avg,
                "Last Demo Price": px,
                "Market Value": q * px,
                "Unrealized P&L": q * px - cost,
            })
        return result

    def trade(self, ticker: str, side: str, quantity: float, fee_rate: float=0.001):
        ticker=ticker.upper().strip(); side=side.upper().strip(); quantity=float(quantity)
        if ticker not in DEMO_QUOTES or side not in ("BUY","SELL") or quantity <= 0:
            raise USDTradingError("Invalid symbol, side, or quantity.")
        now=datetime.now(timezone.utc).isoformat()
        with self._connect() as con:
            quote=con.execute("SELECT price FROM quotes WHERE ticker=?",(ticker,)).fetchone()
            acct=con.execute("SELECT cash FROM account WHERE id=1").fetchone()
            if not quote or not acct: raise USDTradingError("Account or quote unavailable.")
            price=float(quote["price"]); gross=price*quantity; fee=gross*fee_rate
            if side=="BUY":
                delta=-(gross+fee)
                if -delta > float(acct["cash"])+1e-8:
                    raise USDTradingError("Insufficient virtual USD cash.")
            else:
                held=con.execute("""SELECT COALESCE(SUM(CASE WHEN side='BUY' THEN quantity ELSE -quantity END),0) q
                                    FROM orders WHERE ticker=?""",(ticker,)).fetchone()["q"]
                if quantity > float(held)+1e-8: raise USDTradingError("Not enough shares to sell.")
                delta=gross-fee
            con.execute("INSERT INTO orders(created_at,ticker,side,quantity,price,gross,fee,cash_delta,note) VALUES(?,?,?,?,?,?,?,?,?)",
                        (now,ticker,side,quantity,price,gross,fee,delta,"USD paper trade; simulated demo quote"))
            con.execute("UPDATE account SET cash=cash+?,updated_at=? WHERE id=1",(delta,now))
        return {"ticker":ticker,"side":side,"quantity":quantity,"price":price,"gross":gross,"fee":fee,"cash_delta":delta}

    def summary(self):
        with self._connect() as con:
            acct=dict(con.execute("SELECT * FROM account WHERE id=1").fetchone())
        positions=self.positions()
        cash=float(acct["cash"]); market=sum(p["Market Value"] for p in positions)
        unrealized=sum(p["Unrealized P&L"] for p in positions)
        return {"cash":cash,"market_value":market,"equity":cash+market,
                "initial_capital":float(acct["initial_capital"]),
                "unrealized_pnl":unrealized,"total_return":(cash+market)/float(acct["initial_capital"])-1}

    def orders(self, limit=100):
        with self._connect() as con:
            return [dict(r) for r in con.execute("SELECT * FROM orders ORDER BY id DESC LIMIT ?",(int(limit),))]
