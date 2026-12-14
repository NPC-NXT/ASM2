"""Headless Streamlit AppTest suite for app.py and all workspace pages."""
from __future__ import annotations

from pathlib import Path
import unittest

from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PAGES = [
    "pages/01_Tong_quan.py",
    "pages/02_Quan_ly_du_lieu.py",
    "pages/03_Chat_luong_du_lieu.py",
    "pages/04_Phan_tich_du_lieu.py",
    "pages/05_Machine_Learning.py",
    "pages/06_Du_bao.py",
    "pages/07_Mo_hinh.py",
    "pages/08_Settings.py",
    "pages/09_Stock_Prediction_Simulator.py",
    "pages/10_HOSE_AI_Assistant.py",
]


class StreamlitAppUITests(unittest.TestCase):
    def test_entrypoint_app_renders_without_exception(self):
        at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=30)
        at.run()
        self.assertFalse(at.exception, f"app.py raised: {at.exception}")
        self.assertEqual(at.session_state["hose_nav"], "Tổng quan")

    def test_all_seven_pages_render_without_exception(self):
        for rel_path in PAGES:
            with self.subTest(page=rel_path):
                at = AppTest.from_file(str(PROJECT_ROOT / rel_path), default_timeout=30)
                at.run()
                self.assertFalse(at.exception, f"{rel_path} raised: {at.exception}")


if __name__ == "__main__":
    unittest.main()
