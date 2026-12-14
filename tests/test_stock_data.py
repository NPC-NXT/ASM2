"""Fixture dữ liệu tổng hợp chỉ dùng kiểm thử module nhập liệu; không phải dữ liệu thị trường."""
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd

from src.data.stock_data import (
    StockFileError,
    PLANNED_TICKERS,
    read_stock_file,
    save_original_file,
    suggest_column_mapping,
    validate_stock_frame,
)
from src.data.universe import RESEARCH_TICKERS


class StockDataImportTests(unittest.TestCase):
    def test_research_universe_has_43_unique_tickers(self):
        self.assertEqual(len(RESEARCH_TICKERS), 43)
        self.assertEqual(len(set(RESEARCH_TICKERS)), 43)

    def test_importer_uses_research_universe_for_ticker_override_scope(self):
        self.assertEqual(tuple(PLANNED_TICKERS), RESEARCH_TICKERS)

    def test_research_ticker_is_not_flagged_as_out_of_scope(self):
        frame = self.fixture.copy()
        frame["Mã CK"] = "FPT"
        result = self._validate(frame)
        self.assertTrue(result.is_valid, result.errors)
        self.assertFalse(any("ngoài danh sách" in warning for warning in result.warnings))

    def setUp(self):
        # Fixture nhỏ, tổng hợp và chỉ dùng trong test.
        self.fixture = pd.DataFrame(
            {
                "Ngày giao dịch": ["2025-01-02", "2025-01-03"],
                "Giá mở cửa": [10.0, 10.5],
                "Giá cao nhất": [11.0, 11.5],
                "Giá thấp nhất": [9.5, 10.0],
                "Giá đóng cửa": [10.5, 11.0],
                "Khối lượng": [1000, 1200],
                "Mã CK": ["ACB", "ACB"],
            }
        )

    def _validate(self, frame):
        mapping = suggest_column_mapping(frame.columns)
        return validate_stock_frame(frame, mapping)

    def test_valid_csv(self):
        content = self.fixture.to_csv(index=False).encode("utf-8")
        raw = read_stock_file("fixture_test.csv", content)
        result = self._validate(raw)
        self.assertTrue(result.is_valid, result.errors)
        self.assertEqual(len(result.data), 2)
        self.assertEqual(result.ticker, "ACB")

    def test_valid_xlsx(self):
        buffer = BytesIO()
        self.fixture.to_excel(buffer, index=False, engine="openpyxl")
        raw = read_stock_file("fixture_test.xlsx", buffer.getvalue())
        result = self._validate(raw)
        self.assertTrue(result.is_valid, result.errors)
        self.assertEqual(result.ticker, "ACB")
        self.assertEqual(len(result.data), 2)

    def test_multiple_tickers_are_recognized_when_ticker_column_exists(self):
        frame = self.fixture.copy()
        frame.loc[1, "Mã CK"] = "BID"
        result = self._validate(frame)
        self.assertTrue(result.is_valid, result.errors)
        self.assertEqual(result.ticker, "ACB, BID")
    def test_missing_required_column_is_rejected(self):
        frame = self.fixture.drop(columns=["Giá cao nhất"])
        result = self._validate(frame)
        self.assertFalse(result.is_valid)
        self.assertTrue(any("High" in error for error in result.errors))

    def test_non_numeric_value_is_rejected(self):
        frame = self.fixture.copy()
        frame["Giá mở cửa"] = frame["Giá mở cửa"].astype(object)
        frame.loc[0, "Giá mở cửa"] = "không phải số"
        result = self._validate(frame)
        self.assertFalse(result.is_valid)
        self.assertEqual(result.invalid_type_counts["Open"], 1)

    def test_invalid_date_is_rejected(self):
        frame = self.fixture.copy()
        frame.loc[0, "Ngày giao dịch"] = "31/02/2025"
        result = self._validate(frame)
        self.assertFalse(result.is_valid)
        self.assertEqual(result.invalid_date_count, 1)

    def test_duplicate_ticker_date_is_detected_without_deleting_rows(self):
        frame = pd.concat([self.fixture, self.fixture.iloc[[0]]], ignore_index=True)
        result = self._validate(frame)
        self.assertFalse(result.is_valid)
        self.assertEqual(result.duplicate_key_count, 2)
        self.assertEqual(len(result.data), 3)

    def test_missing_value_is_reported(self):
        frame = self.fixture.copy()
        frame.loc[0, "Giá đóng cửa"] = float("nan")
        result = self._validate(frame)
        self.assertFalse(result.is_valid)
        self.assertEqual(result.missing_counts["Close"], 1)

    def test_invalid_ohlc_relationship_is_reported(self):
        frame = self.fixture.copy()
        frame.loc[0, "Giá thấp nhất"] = 12.0
        result = self._validate(frame)
        self.assertFalse(result.is_valid)
        self.assertEqual(result.invalid_price_count, 1)
    def test_infinite_price_is_rejected(self):
        frame = self.fixture.copy()
        frame.loc[0, "Giá đóng cửa"] = float("inf")
        result = self._validate(frame)
        self.assertFalse(result.is_valid)
        self.assertEqual(result.invalid_price_count, 1)
    def test_empty_file_is_rejected(self):
        with self.assertRaisesRegex(StockFileError, "File rỗng"):
            read_stock_file("empty.csv", b"")


    def test_original_file_is_saved_exactly_and_never_overwritten(self):
        content = b"original test fixture bytes"
        with TemporaryDirectory() as temp_dir:
            first = save_original_file("fixture_test.csv", content, temp_dir)
            second = save_original_file("fixture_test.csv", content, temp_dir)
            self.assertNotEqual(first, second)
            self.assertEqual(first.read_bytes(), content)
            self.assertEqual(second.read_bytes(), content)

    def test_vietstock_aliases_ma_and_khoi_luong_khop_lenh_with_multiple_tickers(self):
        frame = pd.DataFrame(
            {
                "Mã": ["AAA", "AAM", "ACG"],
                "Ngày": ["27/12/2021", "27/12/2021", "27/12/2021"],
                "Giá mở cửa": [21.35, 11.2, 60.0],
                "Giá cao nhất": [22.25, 11.5, 61.5],
                "Giá thấp nhất": [21.05, 11.0, 59.5],
                "Giá đóng cửa": [21.9, 11.4, 61.0],
                "Khối lượng khớp lệnh": [8671300, 12000, 45000],
            }
        )
        mapping = suggest_column_mapping(frame.columns)
        self.assertEqual(mapping["Ticker"], "Mã")
        self.assertEqual(mapping["Volume"], "Khối lượng khớp lệnh")
        result = validate_stock_frame(frame, mapping)
        self.assertTrue(result.is_valid)
        self.assertEqual(result.ticker, "AAA, AAM, ACG")

    def test_clean_filter_staging_expansion_and_upload_audit(self):
        from src.data.research import (
            analyze_ticker_batch,
            get_active_universe_tickers,
            list_upload_events,
            merge_staging,
            record_upload_event,
        )
        from src.data.stock_data import filter_valid_ohlcv_rows

        frame = pd.DataFrame(
            {
                "Date": ["2024-01-02", "2024-01-03", "2024-01-02", "2024-01-02"],
                "Ticker": ["AAA", "AAA", "AAM", "ACG"],
                "Open": [20.0, 21.0, 10.0, 107.8],  # ACG row violates Open > High
                "High": [21.0, 22.0, 10.5, 105.9],
                "Low": [19.5, 20.5, 9.8, 105.9],
                "Close": [20.5, 21.8, 10.2, 105.9],
                "Volume": [1000, 1500, 500, 2000],
            }
        )
        clean, excluded = filter_valid_ohlcv_rows(frame)
        self.assertEqual(excluded, 1)
        self.assertEqual(len(clean), 3)
        self.assertEqual(set(clean["Ticker"]), {"AAA", "AAM"})

        with TemporaryDirectory() as tmp:
            proc_p = Path(tmp) / "processed.csv"
            stag_p = Path(tmp) / "staging.csv"
            hist_p = Path(tmp) / "history.jsonl"
            pd.DataFrame(
                {
                    "Date": ["2024-01-02"],
                    "Ticker": ["FPT"],
                    "Open": [100.0],
                    "High": [102.0],
                    "Low": [99.0],
                    "Close": [101.0],
                    "Volume": [5000],
                }
            ).to_csv(proc_p, index=False)

            merge_staging(clean, path=stag_p)
            universe = get_active_universe_tickers(proc_p, stag_p)
            self.assertEqual(universe, ["AAA", "AAM", "FPT"])
            stats = analyze_ticker_batch(clean)
            self.assertEqual(set(stats["Mã CP"]), {"AAA", "AAM"})

            record_upload_event(
                filename="multi.csv",
                raw_path="data/raw/multi.csv",
                tickers=["AAA", "AAM"],
                rows_ingested=len(clean),
                rows_excluded=excluded,
                total_universe_after=len(universe),
                date_min="2024-01-02",
                date_max="2024-01-03",
                uploaded_by="tester",
                ticker_summary=stats.to_dict("records"),
                path=hist_p,
            )
            ev = list_upload_events(path=hist_p)
            self.assertEqual(len(ev), 1)
            self.assertEqual(int(ev.iloc[0]["total_universe_after"]), 3)
            self.assertIn("AAA", str(ev.iloc[0]["tickers"]))


if __name__ == "__main__":
    unittest.main()





