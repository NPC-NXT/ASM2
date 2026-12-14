"""Unit tests for secure SQLite AuthService and OAuth 2.0 URL/account helpers."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from src.auth import AuthError, AuthService, build_oauth_authorize_url, get_oauth_config


class AuthServiceTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "auth_test.db"
        self.auth = AuthService(self.db_path)

    def tearDown(self) -> None:
        try:
            self._tmp.cleanup()
        except PermissionError:
            pass

    def test_no_default_backdoor_admin_exists(self) -> None:
        with self.assertRaises(AuthError):
            self.auth.authenticate("admin", "admin1234")

    def test_register_and_login_new_user(self) -> None:
        created = self.auth.register("Nguyen Minh Anh", "minhanh@hose.vn", "secret1234")
        self.assertEqual(created["full_name"], "Nguyen Minh Anh")
        self.assertEqual(created["email"], "minhanh@hose.vn")
        self.assertEqual(created["initials"], "NA")
        self.assertEqual(created["provider"], "local")

        logged_in = self.auth.authenticate("minhanh@hose.vn", "secret1234")
        self.assertEqual(logged_in["user_id"], created["user_id"])

        by_username = self.auth.authenticate(created["username"], "secret1234")
        self.assertEqual(by_username["user_id"], created["user_id"])

    def test_rejects_short_password_and_duplicate_email(self) -> None:
        with self.assertRaises(AuthError):
            self.auth.register("Short Pw", "short@hose.vn", "12345")

        self.auth.register("User One", "dup@hose.vn", "password123")
        with self.assertRaises(AuthError):
            self.auth.register("User Two", "dup@hose.vn", "password456")

    def test_rejects_wrong_password(self) -> None:
        self.auth.register("Test User", "test@hose.vn", "correct123")
        with self.assertRaises(AuthError):
            self.auth.authenticate("test@hose.vn", "wrongpass")

    def test_oauth_config_url_and_upsert(self) -> None:
        fake_secrets = {
            "oauth": {
                "redirect_uri": "http://localhost:8501",
                "google": {"client_id": "g_id", "client_secret": "g_sec"},
                "facebook": {"client_id": "fb_id", "client_secret": "fb_sec"},
                "discord": {"client_id": "dc_id", "client_secret": "dc_sec"},
            }
        }
        for prov in ("google", "facebook", "discord"):
            cfg = get_oauth_config(prov, fake_secrets)
            self.assertIsNotNone(cfg)
            url = build_oauth_authorize_url(prov, "csrf123", cfg)
            self.assertIn(f"state={prov}%3Acsrf123", url)
            self.assertIn("client_id=", url)

        u1 = self.auth.upsert_oauth_user("discord", "dc-999", "Tran Gia Bao", "bao@discord.gg")
        self.assertEqual(u1["provider"], "discord")
        self.assertEqual(u1["initials"], "TB")
        # Calling again returns same linked user
        u2 = self.auth.upsert_oauth_user("discord", "dc-999", "Tran Gia Bao", "bao@discord.gg")
        self.assertEqual(u1["user_id"], u2["user_id"])

    def test_oauth_state_is_persisted_and_single_use(self) -> None:
        token = self.auth.issue_oauth_state(ttl_seconds=300)
        self.assertTrue(token)
        # Survives across a separate AuthService instance (simulating post-redirect WebSocket reconnect)
        fresh_service = AuthService(self.db_path)
        self.assertTrue(fresh_service.consume_oauth_state(token))
        # Replay attempt must be rejected
        self.assertFalse(fresh_service.consume_oauth_state(token))

    def test_oauth_config_ignores_placeholders_and_reads_dotenv(self) -> None:
        placeholder_secrets = {
            "oauth": {
                "redirect_uri": "http://localhost:8501",
                "google": {"client_id": "YOUR_GOOGLE_CLIENT_ID", "client_secret": "YOUR_GOOGLE_CLIENT_SECRET"},
            }
        }
        empty_env = Path(self._tmp.name) / ".env.empty"
        self.assertIsNone(get_oauth_config("google", placeholder_secrets, env_path=empty_env))

        dotenv_file = Path(self._tmp.name) / ".env"
        dotenv_file.write_text(
            'OAUTH_REDIRECT_URI="http://localhost:8501"\n'
            'DISCORD_CLIENT_ID=1234567890\n'
            'DISCORD_CLIENT_SECRET=secret_abc_xyz\n',
            encoding="utf-8",
        )
        cfg = get_oauth_config("discord", None, env_path=dotenv_file)
        self.assertIsNotNone(cfg)
        self.assertEqual(cfg["client_id"], "1234567890")
        self.assertEqual(cfg["client_secret"], "secret_abc_xyz")
        self.assertEqual(cfg["redirect_uri"], "http://localhost:8501")


if __name__ == "__main__":
    unittest.main()
