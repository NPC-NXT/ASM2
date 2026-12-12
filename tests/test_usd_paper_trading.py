import tempfile
import unittest
from pathlib import Path
from src.trading.usd_paper import USDPaperTrading, USDTradingError

class USDPaperTradingTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.db=USDPaperTrading(Path(self.tmp.name)/"paper.db")

    def tearDown(self):
        self.tmp.cleanup()

    def test_starts_with_virtual_usd_capital(self):
        self.assertAlmostEqual(self.db.summary()["cash"],100000.0)

    def test_deposit_is_virtual_and_persisted(self):
        self.db.deposit(2500)
        self.assertAlmostEqual(self.db.summary()["cash"],102500.0)

    def test_buy_sell_and_position_ledger(self):
        self.db.trade("AAPL","BUY",3)
        positions=self.db.positions()
        self.assertEqual(len(positions),1)
        self.assertAlmostEqual(positions[0]["Quantity"],3)
        self.db.trade("AAPL","SELL",1)
        self.assertAlmostEqual(self.db.positions()[0]["Quantity"],2)
        self.assertEqual(len(self.db.orders()),2)

    def test_average_cost_resets_after_full_exit(self):
        self.db.trade("AAPL", "BUY", 2, fee_rate=0.0)
        self.db.trade("AAPL", "SELL", 2, fee_rate=0.0)
        self.db.update_demo_quote("AAPL", 300.0)
        self.db.trade("AAPL", "BUY", 2, fee_rate=0.0)
        pos = self.db.positions()[0]
        self.assertAlmostEqual(pos["Average Cost"], 300.0)
        self.assertAlmostEqual(pos["Unrealized P&L"], 0.0)

    def test_rejects_oversell(self):
        with self.assertRaises(USDTradingError):
            self.db.trade("NVDA","SELL",1)

    def test_rejects_unknown_symbol(self):
        with self.assertRaises(USDTradingError):
            self.db.trade("NOTREAL","BUY",1)

    def test_rejects_insufficient_cash(self):
        with self.assertRaises(USDTradingError):
            self.db.trade("TSLA","BUY",100000)

if __name__=="__main__":
    unittest.main()
