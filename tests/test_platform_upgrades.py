"""Tests for Currency FX, Settings/Preferences, I18n, Interactive Clustering, PDF Reports, and Auth Security."""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from src.auth import AuthError, AuthService
from src.currency import FXRateError, FXRateInfo, convert_amount, format_display_money, get_active_fx_rate, save_fx_rate
from src.dashboard_ui import apply_dashboard_style
from src.i18n import t
from src.models.clustering import lookup_item_in_clusters, run_interactive_clustering
from src.preferences import PreferencesService, format_timestamp_display
from src.reporting.experiment_report import (
    build_clustering_chart_png_bytes,
    build_clustering_markdown_report,
    build_clustering_pdf_bytes,
)


def _synthetic_hose_frame(n_tickers: int = 12, n_days: int = 90) -> pd.DataFrame:
    dates = pd.bdate_range("2025-01-01", periods=n_days)
    rng = np.random.default_rng(99)
    rows = []
    for k in range(n_tickers):
        sym = f"H{k:02d}"
        close = 20.0 + k * 5.0
        vol_scale = 0.008 if k < n_tickers // 2 else 0.025
        for i, d in enumerate(dates):
            close = max(5.0, close * (1.0 + 0.0008 + rng.normal(0.0, vol_scale)))
            rows.append({
                "Date": d,
                "Ticker": sym,
                "Open": close * 0.995,
                "High": close * 1.015,
                "Low": close * 0.985,
                "Close": close,
                "Volume": float(100_000 + (k + 1) * 20_000 + i * 500),
            })
    return pd.DataFrame(rows)


class CurrencyPreferencesAndI18nTests(unittest.TestCase):
    def test_currency_conversion_vnd_usd_and_missing_rate_guard(self):
        with TemporaryDirectory() as tmp:
            db = Path(tmp) / "fx.db"
            fx = save_fx_rate(25_000.0, source="Configured Test", db_path=db)
            loaded = get_active_fx_rate(db_path=db, env={})
            self.assertEqual(loaded.rate, 25_000.0)
            self.assertAlmostEqual(convert_amount(100.0, from_currency="USD", to_currency="VND", rate_usd_vnd=loaded.rate), 2_500_000.0)
            self.assertAlmostEqual(convert_amount(2_500_000.0, from_currency="VND", to_currency="USD", rate_usd_vnd=loaded.rate), 100.0)
            self.assertIn("2,500,000", format_display_money(100.0, base_currency="USD", display_currency="VND", fx=fx))
            with self.assertRaises(FXRateError):
                convert_amount(100.0, from_currency="USD", to_currency="VND", rate_usd_vnd=None)

    def test_preferences_persist_per_user_and_format_timezone_without_mutating_utc(self):
        with TemporaryDirectory() as tmp:
            svc = PreferencesService(Path(tmp) / "prefs.db", Path(tmp) / "settings.json")
            svc.save({"language": "en", "country": "US", "currency": "USD", "date_format": "MM/DD/YYYY", "timezone": "America/New_York"}, user_key="auth_1")
            svc.save({"language": "vi", "country": "VN", "currency": "VND", "date_format": "DD/MM/YYYY", "timezone": "Asia/Ho_Chi_Minh"}, user_key="auth_2")

            p1 = svc.load("auth_1")
            p2 = svc.load("auth_2")
            self.assertEqual(p1["language"], "en")
            self.assertEqual(p1["currency"], "USD")
            self.assertEqual(p2["language"], "vi")
            self.assertEqual(p2["currency"], "VND")

            utc_ts = "2026-06-01T12:00:00+00:00"
            vn_disp = format_timestamp_display(utc_ts, tz_name="Asia/Ho_Chi_Minh", date_format="DD/MM/YYYY")
            ny_disp = format_timestamp_display(utc_ts, tz_name="America/New_York", date_format="MM/DD/YYYY")
            self.assertTrue(vn_disp.startswith("01/06/2026 19:00"))
            self.assertTrue(ny_disp.startswith("06/01/2026 08:00"))

    def test_bilingual_translation_switches_ui_copy_only(self):
        self.assertEqual(t("cls.run_btn", "vi"), "Bắt đầu phân cụm")
        self.assertEqual(t("cls.run_btn", "en"), "Run clustering")
        self.assertEqual(t("nav.Phân cụm", "en"), "Clustering")


class InteractiveClusteringAndReportTests(unittest.TestCase):
    def test_single_multi_and_full_market_clustering_lookup_and_reports(self):
        frame = _synthetic_hose_frame(n_tickers=10, n_days=90)

        # Single stock mode (clusters chronological behavioral windows)
        single_res = run_interactive_clustering(frame, mode="single", single_ticker="H00", algorithm="KMeans", n_clusters=3, language="vi")
        self.assertGreaterEqual(single_res["metadata"]["n_items"], 3)
        self.assertEqual(single_res["metadata"]["analyzed_tickers"], ["H00"])
        self.assertIn("overview", single_res["narrative"])

        # Multi-stock mode
        multi_res = run_interactive_clustering(
            frame, mode="multi", tickers=["H00", "H01", "H02", "H06", "H07", "H08"],
            algorithm="Agglomerative", n_clusters=3, language="en",
        )
        self.assertEqual(multi_res["metadata"]["n_items"], 6)
        self.assertEqual(multi_res["metadata"]["n_clusters_formed"], 3)

        # Full market mode + lookup + exports (PDF / PNG / Markdown)
        mkt_res = run_interactive_clustering(frame, mode="market", algorithm="KMeans", n_clusters=3, language="vi")
        self.assertEqual(mkt_res["metadata"]["n_items"], 10)
        lu = lookup_item_in_clusters(mkt_res, "H00")
        self.assertIsNotNone(lu)
        self.assertEqual(lu["ticker"], "H00")
        self.assertFalse(lu["comparison"].empty)

        pdf_bytes = build_clustering_pdf_bytes(mkt_res, language="vi")
        self.assertTrue(pdf_bytes.startswith(b"%PDF"))
        png_bytes = build_clustering_chart_png_bytes(mkt_res, chart_kind="pca", highlight_item="H00")
        self.assertTrue(png_bytes.startswith(b"\x89PNG"))
        md = build_clustering_markdown_report(mkt_res, language="vi")
        self.assertIn("KMeans", md)
        self.assertIn("H00", md)


class AuthSecurityAndLinkingTests(unittest.TestCase):
    def test_google_linking_prevents_unsafe_auto_merge_and_lockout(self):
        with TemporaryDirectory() as tmp:
            auth = AuthService(Path(tmp) / "auth.db")
            local = auth.register("Nguyen Anh", "anh@hose.vn", "StrongPass123")

            # Unlinked OAuth sign-in with matching local email must NOT silently hijack account
            with self.assertRaises(AuthError):
                auth.upsert_oauth_user("google", "g-123", "Nguyen Anh", "anh@hose.vn", email_verified=True)

            # Explicit verified linking succeeds
            auth.link_oauth_provider(local["user_id"], provider="google", provider_user_id="g-123", provider_email="anh@hose.vn")
            sec = auth.get_security_overview(local["user_id"])
            self.assertTrue(sec["has_password"])
            self.assertEqual(sec["linked_providers"][0]["provider"], "google")

            # Now OAuth sign-in resolves the linked account cleanly
            logged = auth.upsert_oauth_user("google", "g-123", "Nguyen Anh", "anh@hose.vn")
            self.assertEqual(logged["user_id"], local["user_id"])

            # Unlink allowed because local password still exists
            auth.unlink_oauth_provider(local["user_id"], "google")
            self.assertEqual(auth.get_security_overview(local["user_id"])["linked_providers"], [])

            # OAuth-only user cannot unlink their sole sign-in method without setting a password first
            oauth_only = auth.upsert_oauth_user("google", "g-999", "OAuth User", "oauth@hose.vn")
            with self.assertRaises(AuthError):
                auth.unlink_oauth_provider(oauth_only["user_id"], "google")

    def test_change_password_and_session_revocation(self):
        with TemporaryDirectory() as tmp:
            auth = AuthService(Path(tmp) / "auth.db")
            u = auth.register("Session User", "sess@hose.vn", "OldPass123")
            t1 = auth.create_session(u["user_id"])
            t2 = auth.create_session(u["user_id"])
            self.assertTrue(auth.is_session_valid(t1))
            self.assertTrue(auth.is_session_valid(t2))

            revoked = auth.revoke_other_sessions(u["user_id"], t2)
            self.assertEqual(revoked, 1)
            self.assertFalse(auth.is_session_valid(t1))
            self.assertTrue(auth.is_session_valid(t2))

            auth.change_password(u["user_id"], "OldPass123", "NewPass456")
            with self.assertRaises(AuthError):
                auth.authenticate("sess@hose.vn", "OldPass123")
            self.assertEqual(auth.authenticate("sess@hose.vn", "NewPass456")["user_id"], u["user_id"])

    def test_dashboard_style_hides_streamlit_header_chrome(self):
        import inspect
        src_text = inspect.getsource(apply_dashboard_style)
        self.assertIn('[data-testid="stHeader"]', src_text)
        self.assertIn('[data-testid="stToolbar"]', src_text)
        self.assertIn("#MainMenu", src_text)


if __name__ == "__main__":
    unittest.main()
