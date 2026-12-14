"""Local SQLite authentication + real OAuth 2.0 (Google, Facebook, Discord) for HOSE Analytics.

- Local accounts use Python stdlib PBKDF2-HMAC-SHA256 password hashing with per-user random salt.
- No hardcoded or auto-seeded default passwords; users must register or sign in via configured OAuth.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import json
import os
from pathlib import Path
import re
import secrets
import sqlite3
from typing import Any, Iterator
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from src.data.database import DEFAULT_DB_PATH

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ENV_PATH = PROJECT_ROOT / ".env"
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_PBKDF2_ITERATIONS = 120_000

OAUTH_PROVIDERS: dict[str, dict[str, str]] = {
    "google": {
        "label": "Google",
        "authorize_url": "https://accounts.google.com/o/oauth2/v2/auth",
        "token_url": "https://oauth2.googleapis.com/token",
        "userinfo_url": "https://www.googleapis.com/oauth2/v3/userinfo",
        "scope": "openid email profile",
        "env_prefix": "GOOGLE",
    },
    "facebook": {
        "label": "Facebook",
        "authorize_url": "https://www.facebook.com/v21.0/dialog/oauth",
        "token_url": "https://graph.facebook.com/v21.0/oauth/access_token",
        "userinfo_url": "https://graph.facebook.com/me?fields=id,name,email",
        "scope": "email public_profile",
        "env_prefix": "FACEBOOK",
    },
    "discord": {
        "label": "Discord",
        "authorize_url": "https://discord.com/api/oauth2/authorize",
        "token_url": "https://discord.com/api/oauth2/token",
        "userinfo_url": "https://discord.com/api/users/@me",
        "scope": "identify email",
        "env_prefix": "DISCORD",
    },
}


class AuthError(ValueError):
    """Validation, credential, or OAuth error raised during sign-in or registration."""


def _hash_password(password: str, salt_hex: str) -> str:
    dk = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        bytes.fromhex(salt_hex),
        _PBKDF2_ITERATIONS,
    )
    return dk.hex()


def _make_initials(full_name: str, fallback: str = "HA") -> str:
    parts = [p for p in full_name.strip().split() if p]
    if len(parts) >= 2:
        return (parts[0][0] + parts[-1][0]).upper()
    if len(parts) == 1:
        return parts[0][:2].upper()
    return fallback[:2].upper()


def _load_dotenv_map(env_path: str | Path = DEFAULT_ENV_PATH) -> dict[str, str]:
    path = Path(env_path)
    if not path.exists():
        return {}
    result: dict[str, str] = {}
    try:
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip()
            if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
                val = val[1:-1]
            if key:
                result[key] = val
    except OSError:
        return {}
    return result


def _is_placeholder(value: str) -> bool:
    upper = value.strip().upper()
    return not upper or upper.startswith("YOUR_") or upper in {"CHANGEME", "NONE", "NULL"}


def get_oauth_config(
    provider: str,
    secrets_mapping: Any = None,
    env_path: str | Path = DEFAULT_ENV_PATH,
) -> dict[str, str] | None:
    """Resolve OAuth 2.0 client credentials for Google, Facebook, or Discord from secrets, env, or .env."""
    meta = OAUTH_PROVIDERS.get(provider)
    if meta is None:
        return None

    prefix = meta["env_prefix"]
    client_id = ""
    client_secret = ""
    redirect_uri = ""

    # 1. Check Streamlit secrets ([oauth.<provider>] and shared [oauth] redirect_uri)
    if secrets_mapping is not None:
        try:
            oauth_sec = secrets_mapping.get("oauth", {})
            if isinstance(oauth_sec, dict) or hasattr(oauth_sec, "get"):
                redirect_uri = str(oauth_sec.get("redirect_uri", "") or "").strip()
                prov_sec = oauth_sec.get(provider, {})
                if isinstance(prov_sec, dict) or hasattr(prov_sec, "get"):
                    client_id = str(prov_sec.get("client_id", "") or "").strip()
                    client_secret = str(prov_sec.get("client_secret", "") or "").strip()
                    if prov_sec.get("redirect_uri"):
                        redirect_uri = str(prov_sec.get("redirect_uri")).strip()
        except Exception:
            pass

    # 2. Fallback to process environment variables, then local .env file
    dotenv = _load_dotenv_map(env_path)
    client_id = client_id or os.environ.get(f"{prefix}_CLIENT_ID", "").strip() or dotenv.get(f"{prefix}_CLIENT_ID", "").strip()
    client_secret = client_secret or os.environ.get(f"{prefix}_CLIENT_SECRET", "").strip() or dotenv.get(f"{prefix}_CLIENT_SECRET", "").strip()
    redirect_uri = (
        redirect_uri
        or os.environ.get(f"{prefix}_REDIRECT_URI", "").strip()
        or dotenv.get(f"{prefix}_REDIRECT_URI", "").strip()
        or os.environ.get("OAUTH_REDIRECT_URI", "").strip()
        or dotenv.get("OAUTH_REDIRECT_URI", "").strip()
        or "http://localhost:8501"
    )

    if _is_placeholder(client_id) or _is_placeholder(client_secret):
        return None
    return {
        "provider": provider,
        "client_id": client_id,
        "client_secret": client_secret,
        "redirect_uri": redirect_uri,
    }


def build_oauth_authorize_url(provider: str, state_token: str, config: dict[str, str]) -> str:
    """Build the OAuth 2.0 authorization redirect URL with CSRF state token."""
    meta = OAUTH_PROVIDERS[provider]
    params: dict[str, str] = {
        "client_id": config["client_id"],
        "redirect_uri": config["redirect_uri"],
        "response_type": "code",
        "scope": meta["scope"],
        "state": f"{provider}:{state_token}",
    }
    if provider == "google":
        params["access_type"] = "online"
        params["prompt"] = "select_account"
    return f"{meta['authorize_url']}?{urlencode(params)}"


def exchange_oauth_code(provider: str, code: str, config: dict[str, str]) -> dict[str, str]:
    """Exchange an OAuth 2.0 authorization code for a verified user profile."""
    meta = OAUTH_PROVIDERS.get(provider)
    if meta is None:
        raise AuthError(f"Nhà cung cấp đăng nhập không hợp lệ: {provider}")

    token_payload = urlencode(
        {
            "client_id": config["client_id"],
            "client_secret": config["client_secret"],
            "code": code,
            "redirect_uri": config["redirect_uri"],
            "grant_type": "authorization_code",
        }
    ).encode("utf-8")

    token_req = Request(
        meta["token_url"],
        data=token_payload,
        headers={
            "Content-Type": "application/x-www-form-urlencoded",
            "Accept": "application/json",
            "User-Agent": "HOSE-Analytics/2.0",
        },
        method="POST",
    )
    try:
        with urlopen(token_req, timeout=15) as resp:
            token_data = json.loads(resp.read().decode("utf-8"))
    except HTTPError as exc:
        detail = ""
        try:
            err_body = json.loads(exc.read().decode("utf-8"))
            if isinstance(err_body, dict):
                err_obj = err_body.get("error")
                if isinstance(err_obj, dict):
                    detail = str(err_obj.get("message") or err_obj)
                else:
                    detail = str(err_body.get("error_description") or err_obj or "")
        except Exception:
            detail = str(exc)
        raise AuthError(f"Không thể xác thực mã {meta['label']}: {detail or exc}") from exc
    except (URLError, ValueError) as exc:
        raise AuthError(f"Không thể xác thực mã {meta['label']}: {exc}") from exc

    access_token = str(token_data.get("access_token", "")).strip()
    if not access_token:
        raise AuthError(f"{meta['label']} không trả về access_token hợp lệ.")

    info_req = Request(
        meta["userinfo_url"],
        headers={
            "Authorization": f"Bearer {access_token}",
            "Accept": "application/json",
            "User-Agent": "HOSE-Analytics/2.0",
        },
        method="GET",
    )
    try:
        with urlopen(info_req, timeout=15) as resp:
            profile = json.loads(resp.read().decode("utf-8"))
    except (HTTPError, URLError, ValueError) as exc:
        raise AuthError(f"Không thể đọc thông tin tài khoản {meta['label']}: {exc}") from exc

    provider_uid = str(profile.get("sub") or profile.get("id") or "").strip()
    if not provider_uid:
        raise AuthError(f"Không nhận được định danh người dùng từ {meta['label']}.")

    full_name = str(
        profile.get("name")
        or profile.get("global_name")
        or profile.get("username")
        or f"User {provider_uid[:6]}"
    ).strip()
    email = str(profile.get("email") or "").strip().lower()
    if not email:
        email = f"{provider}_{provider_uid}@oauth.local"

    return {
        "provider": provider,
        "provider_user_id": provider_uid,
        "full_name": full_name,
        "email": email,
        "email_verified": bool(profile.get("email_verified", False)),
    }


class AuthService:
    """Thread-safe local user registry backed by SQLite (zero default backdoor accounts)."""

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
                CREATE TABLE IF NOT EXISTS users (
                    user_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT NOT NULL UNIQUE,
                    full_name TEXT NOT NULL,
                    email TEXT NOT NULL UNIQUE,
                    password_hash TEXT NOT NULL,
                    salt TEXT NOT NULL,
                    role TEXT NOT NULL DEFAULT 'Researcher',
                    provider TEXT NOT NULL DEFAULT 'local',
                    provider_user_id TEXT,
                    email_verified INTEGER NOT NULL DEFAULT 0,
                    created_at_utc TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS oauth_states (
                    token TEXT PRIMARY KEY,
                    expires_at_utc TEXT NOT NULL,
                    action TEXT NOT NULL DEFAULT 'login',
                    link_user_id INTEGER
                );
                CREATE TABLE IF NOT EXISTS user_oauth_links (
                    link_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
                    provider TEXT NOT NULL,
                    provider_user_id TEXT NOT NULL,
                    provider_email TEXT NOT NULL DEFAULT '',
                    linked_at_utc TEXT NOT NULL,
                    UNIQUE (provider, provider_user_id),
                    UNIQUE (user_id, provider)
                );
                CREATE TABLE IF NOT EXISTS user_sessions (
                    session_token TEXT PRIMARY KEY,
                    user_id INTEGER NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
                    created_at_utc TEXT NOT NULL,
                    last_seen_utc TEXT NOT NULL,
                    revoked INTEGER NOT NULL DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS password_resets (
                    reset_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
                    code_hash TEXT NOT NULL,
                    salt TEXT NOT NULL,
                    expires_at_utc TEXT NOT NULL,
                    used INTEGER NOT NULL DEFAULT 0,
                    created_at_utc TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_users_email ON users (email);
                CREATE INDEX IF NOT EXISTS idx_users_username ON users (username);
                CREATE INDEX IF NOT EXISTS idx_oauth_links_user ON user_oauth_links (user_id);
                CREATE INDEX IF NOT EXISTS idx_user_sessions_user ON user_sessions (user_id, revoked);
                """
            )
            cols = {r["name"] for r in conn.execute("PRAGMA table_info(users)").fetchall()}
            if "provider" not in cols:
                conn.execute("ALTER TABLE users ADD COLUMN provider TEXT NOT NULL DEFAULT 'local'")
            if "provider_user_id" not in cols:
                conn.execute("ALTER TABLE users ADD COLUMN provider_user_id TEXT")
            if "email_verified" not in cols:
                conn.execute("ALTER TABLE users ADD COLUMN email_verified INTEGER NOT NULL DEFAULT 0")

            state_cols = {r["name"] for r in conn.execute("PRAGMA table_info(oauth_states)").fetchall()}
            if "action" not in state_cols:
                conn.execute("ALTER TABLE oauth_states ADD COLUMN action TEXT NOT NULL DEFAULT 'login'")
            if "link_user_id" not in state_cols:
                conn.execute("ALTER TABLE oauth_states ADD COLUMN link_user_id INTEGER")

            # Migrate legacy OAuth users cleanly into user_oauth_links
            legacy_rows = conn.execute(
                "SELECT user_id, provider, provider_user_id, email, created_at_utc FROM users WHERE provider != 'local' AND provider_user_id IS NOT NULL"
            ).fetchall()
            for r in legacy_rows:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO user_oauth_links (user_id, provider, provider_user_id, provider_email, linked_at_utc)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (r["user_id"], r["provider"], r["provider_user_id"], r["email"], r["created_at_utc"]),
                )

            # Remove legacy hardcoded demo admin account if present
            conn.execute(
                "DELETE FROM users WHERE LOWER(username) = 'admin' AND LOWER(email) = 'admin@hose.vn'"
            )

    def issue_oauth_state(
        self,
        ttl_seconds: int = 600,
        *,
        action: str = "login",
        user_id: int | None = None,
    ) -> str:
        """Create and persist a short-lived CSRF state token (supports 'login' and 'link')."""
        now = datetime.now(timezone.utc)
        now_iso = now.isoformat()
        exp_iso = (now + timedelta(seconds=max(60, int(ttl_seconds)))).isoformat()
        token = secrets.token_urlsafe(24)
        clean_action = "link" if action == "link" and user_id is not None else "login"
        with self._connect() as conn:
            conn.execute("DELETE FROM oauth_states WHERE expires_at_utc < ?", (now_iso,))
            conn.execute(
                "INSERT INTO oauth_states (token, expires_at_utc, action, link_user_id) VALUES (?, ?, ?, ?)",
                (token, exp_iso, clean_action, int(user_id) if user_id is not None else None),
            )
        return token

    def consume_oauth_state_info(self, token: str) -> dict[str, Any] | None:
        """Verify and consume single-use CSRF token, returning {'action', 'link_user_id'} or None."""
        clean = (token or "").strip()
        if not clean:
            return None
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute("DELETE FROM oauth_states WHERE expires_at_utc < ?", (now_iso,))
            row = conn.execute(
                "SELECT action, link_user_id FROM oauth_states WHERE token = ? AND expires_at_utc >= ?",
                (clean, now_iso),
            ).fetchone()
            if row is None:
                return None
            cur = conn.execute("DELETE FROM oauth_states WHERE token = ?", (clean,))
            if cur.rowcount != 1:
                return None
            return {
                "action": str(row["action"] or "login"),
                "link_user_id": int(row["link_user_id"]) if row["link_user_id"] is not None else None,
            }

    def consume_oauth_state(self, token: str) -> bool:
        """Verify and consume a single-use OAuth CSRF state token."""
        return self.consume_oauth_state_info(token) is not None

    def _row_to_user(self, row: sqlite3.Row) -> dict[str, Any]:
        return {
            "user_id": int(row["user_id"]),
            "username": str(row["username"]),
            "full_name": str(row["full_name"]),
            "email": str(row["email"]),
            "role": str(row["role"]),
            "provider": str(row["provider"] if "provider" in row.keys() else "local"),
            "email_verified": bool(row["email_verified"] if "email_verified" in row.keys() else 0),
            "initials": _make_initials(str(row["full_name"]), str(row["username"])),
        }

    def get_user(self, user_id: int) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM users WHERE user_id = ?", (int(user_id),)).fetchone()
        return self._row_to_user(row) if row is not None else None

    def update_profile(self, user_id: int, *, full_name: str) -> dict[str, Any]:
        clean_name = (full_name or "").strip()
        if len(clean_name) < 2:
            raise AuthError("Họ và tên cần ít nhất 2 ký tự.")
        with self._connect() as conn:
            conn.execute("UPDATE users SET full_name = ? WHERE user_id = ?", (clean_name, int(user_id)))
            row = conn.execute("SELECT * FROM users WHERE user_id = ?", (int(user_id),)).fetchone()
        if row is None:
            raise AuthError("Không tìm thấy tài khoản.")
        return self._row_to_user(row)

    def authenticate(self, identifier: str, password: str) -> dict[str, Any]:
        """Authenticate a registered local account by username or email."""
        ident = (identifier or "").strip().lower()
        pw = password or ""
        if not ident or not pw:
            raise AuthError("Vui lòng nhập đầy đủ tên đăng nhập (hoặc email) và mật khẩu.")

        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM users WHERE LOWER(username) = ? OR LOWER(email) = ?",
                (ident, ident),
            ).fetchone()

        if row is None:
            raise AuthError("Tài khoản chưa tồn tại. Vui lòng bấm Đăng ký để tạo tài khoản mới.")

        if not str(row["password_hash"]):
            prov_lbl = OAUTH_PROVIDERS.get(str(row["provider"]), {}).get("label", str(row["provider"]))
            raise AuthError(f"Tài khoản này được tạo qua {prov_lbl} và chưa đặt mật khẩu cục bộ. Vui lòng đăng nhập bằng {prov_lbl}.")

        computed = _hash_password(pw, str(row["salt"]))
        if not hmac.compare_digest(computed, str(row["password_hash"])):
            raise AuthError("Mật khẩu không chính xác. Vui lòng thử lại.")

        return self._row_to_user(row)

    def register(self, full_name: str, email: str, password: str) -> dict[str, Any]:
        """Register a new local account and return its user profile dict."""
        clean_name = (full_name or "").strip()
        clean_email = (email or "").strip().lower()
        pw = password or ""

        if len(clean_name) < 2:
            raise AuthError("Họ và tên cần ít nhất 2 ký tự.")
        if not _EMAIL_RE.match(clean_email):
            raise AuthError("Địa chỉ email không đúng định dạng (ví dụ: ten@domain.com).")
        if len(pw) < 8:
            raise AuthError("Mật khẩu cần có ít nhất 8 ký tự.")

        base_username = re.sub(r"[^a-z0-9_]+", "", clean_email.split("@")[0].lower()) or "user"
        salt = secrets.token_hex(16)
        pw_hash = _hash_password(pw, salt)
        now = datetime.now(timezone.utc).isoformat()

        with self._connect() as conn:
            exists_email = conn.execute(
                "SELECT 1 FROM users WHERE LOWER(email) = ?",
                (clean_email,),
            ).fetchone()
            if exists_email is not None:
                raise AuthError("Email này đã được đăng ký. Vui lòng đăng nhập hoặc dùng email khác.")

            username = base_username
            suffix = 1
            while conn.execute("SELECT 1 FROM users WHERE LOWER(username) = ?", (username,)).fetchone():
                suffix += 1
                username = f"{base_username}{suffix}"

            cur = conn.execute(
                """
                INSERT INTO users (username, full_name, email, password_hash, salt, role, provider, provider_user_id, email_verified, created_at_utc)
                VALUES (?, ?, ?, ?, ?, ?, 'local', NULL, 0, ?)
                """,
                (username, clean_name, clean_email, pw_hash, salt, "Researcher", now),
            )
            row = conn.execute("SELECT * FROM users WHERE user_id = ?", (cur.lastrowid,)).fetchone()

        return self._row_to_user(row)

    def upsert_oauth_user(
        self,
        provider: str,
        provider_user_id: str,
        full_name: str,
        email: str,
        *,
        email_verified: bool = False,
    ) -> dict[str, Any]:
        """Sign in or create a user authenticated via OAuth 2.0 without unsafe email-only hijacking."""
        clean_email = (email or "").strip().lower()
        clean_name = (full_name or "").strip() or "HOSE User"
        now = datetime.now(timezone.utc).isoformat()

        with self._connect() as conn:
            linked = conn.execute(
                """
                SELECT u.* FROM user_oauth_links l
                JOIN users u ON u.user_id = l.user_id
                WHERE l.provider = ? AND l.provider_user_id = ?
                """,
                (provider, provider_user_id),
            ).fetchone()
            if linked is not None:
                return self._row_to_user(linked)

            by_email = conn.execute(
                "SELECT * FROM users WHERE LOWER(email) = ?",
                (clean_email,),
            ).fetchone()
            if by_email is not None:
                # Strict rule: never auto-link a local password account just because emails match.
                if str(by_email["password_hash"]) or str(by_email["provider"]) != provider:
                    prov_lbl = OAUTH_PROVIDERS.get(provider, {}).get("label", provider)
                    raise AuthError(
                        f"Email {clean_email} đã tồn tại dưới tài khoản khác và chưa liên kết {prov_lbl}. "
                        f"Vui lòng đăng nhập vào tài khoản hiện có rồi kết nối {prov_lbl} trong mục Bảo mật."
                    )
                conn.execute(
                    """
                    INSERT OR IGNORE INTO user_oauth_links (user_id, provider, provider_user_id, provider_email, linked_at_utc)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (by_email["user_id"], provider, provider_user_id, clean_email, now),
                )
                return self._row_to_user(by_email)

            base_username = re.sub(r"[^a-z0-9_]+", "", clean_email.split("@")[0].lower()) or provider
            username = base_username
            suffix = 1
            while conn.execute("SELECT 1 FROM users WHERE LOWER(username) = ?", (username,)).fetchone():
                suffix += 1
                username = f"{base_username}{suffix}"

            salt = secrets.token_hex(16)
            cur = conn.execute(
                """
                INSERT INTO users (username, full_name, email, password_hash, salt, role, provider, provider_user_id, email_verified, created_at_utc)
                VALUES (?, ?, ?, '', ?, ?, ?, ?, ?, ?)
                """,
                (
                    username,
                    clean_name,
                    clean_email,
                    salt,
                    f"{provider.title()} Member",
                    provider,
                    provider_user_id,
                    1 if email_verified else 0,
                    now,
                ),
            )
            uid = int(cur.lastrowid)
            conn.execute(
                """
                INSERT INTO user_oauth_links (user_id, provider, provider_user_id, provider_email, linked_at_utc)
                VALUES (?, ?, ?, ?, ?)
                """,
                (uid, provider, provider_user_id, clean_email, now),
            )
            created = conn.execute("SELECT * FROM users WHERE user_id = ?", (uid,)).fetchone()
            return self._row_to_user(created)

    def link_oauth_provider(
        self,
        user_id: int,
        *,
        provider: str,
        provider_user_id: str,
        provider_email: str,
    ) -> dict[str, Any]:
        """Bind a verified OAuth identity to an explicitly authenticated existing account."""
        uid = int(user_id)
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            owner = conn.execute(
                "SELECT user_id FROM user_oauth_links WHERE provider = ? AND provider_user_id = ?",
                (provider, provider_user_id),
            ).fetchone()
            if owner is not None and int(owner["user_id"]) != uid:
                raise AuthError("Tài khoản OAuth này đã được liên kết với một người dùng khác.")

            conn.execute(
                """
                INSERT INTO user_oauth_links (user_id, provider, provider_user_id, provider_email, linked_at_utc)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(user_id, provider) DO UPDATE SET
                    provider_user_id = excluded.provider_user_id,
                    provider_email = excluded.provider_email,
                    linked_at_utc = excluded.linked_at_utc
                """,
                (uid, provider, provider_user_id, (provider_email or "").strip().lower(), now),
            )
            row = conn.execute("SELECT * FROM users WHERE user_id = ?", (uid,)).fetchone()
        if row is None:
            raise AuthError("Không tìm thấy tài khoản đích.")
        return self._row_to_user(row)

    def unlink_oauth_provider(self, user_id: int, provider: str) -> None:
        """Disconnect an OAuth provider only if another authentication method remains active."""
        uid = int(user_id)
        with self._connect() as conn:
            user_row = conn.execute("SELECT password_hash, provider FROM users WHERE user_id = ?", (uid,)).fetchone()
            if user_row is None:
                raise AuthError("Không tìm thấy tài khoản.")
            links = conn.execute("SELECT provider FROM user_oauth_links WHERE user_id = ?", (uid,)).fetchall()
            other_links = [str(r["provider"]) for r in links if str(r["provider"]) != provider]
            has_password = bool(str(user_row["password_hash"]))
            if not has_password and not other_links:
                raise AuthError(
                    "Không thể ngắt kết nối phương thức đăng nhập duy nhất. Hãy đặt mật khẩu cục bộ trước khi ngắt liên kết."
                )
            conn.execute("DELETE FROM user_oauth_links WHERE user_id = ? AND provider = ?", (uid, provider))
            if str(user_row["provider"]) == provider:
                next_prov = "local" if has_password else other_links[0]
                conn.execute("UPDATE users SET provider = ? WHERE user_id = ?", (next_prov, uid))

    def change_password(self, user_id: int, current_password: str, new_password: str) -> None:
        uid = int(user_id)
        if len(new_password or "") < 8:
            raise AuthError("Mật khẩu mới cần tối thiểu 8 ký tự.")
        with self._connect() as conn:
            row = conn.execute("SELECT password_hash, salt FROM users WHERE user_id = ?", (uid,)).fetchone()
            if row is None:
                raise AuthError("Không tìm thấy tài khoản.")
            if str(row["password_hash"]):
                if not current_password:
                    raise AuthError("Vui lòng nhập mật khẩu hiện tại.")
                computed = _hash_password(current_password, str(row["salt"]))
                if not hmac.compare_digest(computed, str(row["password_hash"])):
                    raise AuthError("Mật khẩu hiện tại không chính xác.")
            new_salt = secrets.token_hex(16)
            new_hash = _hash_password(new_password, new_salt)
            conn.execute(
                "UPDATE users SET password_hash = ?, salt = ? WHERE user_id = ?",
                (new_hash, new_salt, uid),
            )

    def request_password_reset(self, email: str) -> dict[str, Any]:
        """Create hashed password reset code; sends email only when SMTP_HOST is configured."""
        clean_email = (email or "").strip().lower()
        if not _EMAIL_RE.match(clean_email):
            raise AuthError("Vui lòng nhập email hợp lệ.")
        with self._connect() as conn:
            user = conn.execute("SELECT user_id, email FROM users WHERE LOWER(email) = ?", (clean_email,)).fetchone()
            if user is None:
                raise AuthError("Không tìm thấy tài khoản ứng với email này.")
            code = f"{secrets.randbelow(900000) + 100000}"
            salt = secrets.token_hex(16)
            code_hash = _hash_password(code, salt)
            now = datetime.now(timezone.utc)
            exp = (now + timedelta(minutes=15)).isoformat()
            conn.execute(
                """
                INSERT INTO password_resets (user_id, code_hash, salt, expires_at_utc, used, created_at_utc)
                VALUES (?, ?, ?, ?, 0, ?)
                """,
                (user["user_id"], code_hash, salt, exp, now.isoformat()),
            )
        smtp_host = os.environ.get("SMTP_HOST", "").strip()
        if smtp_host:
            # Delivery attempt only if SMTP is configured
            try:
                import smtplib
                from email.message import EmailMessage

                msg = EmailMessage()
                msg["Subject"] = "HOSE Analytics - Password Reset Code"
                msg["From"] = os.environ.get("SMTP_FROM", "noreply@hose-analytics.local")
                msg["To"] = clean_email
                msg.set_content(f"Mã khôi phục mật khẩu của bạn là: {code} (hiệu lực 15 phút).")
                port = int(os.environ.get("SMTP_PORT", "587"))
                with smtplib.SMTP(smtp_host, port, timeout=10) as s:
                    if os.environ.get("SMTP_TLS", "1") == "1":
                        s.starttls()
                    u, p = os.environ.get("SMTP_USER", ""), os.environ.get("SMTP_PASS", "")
                    if u and p:
                        s.login(u, p)
                    s.send_message(msg)
                return {"sent": True, "message": "Đã gửi mã khôi phục về email của bạn."}
            except Exception as exc:
                raise AuthError(f"Lỗi gửi email SMTP: {type(exc).__name__}") from exc
        return {
            "sent": False,
            "message": "Máy chủ chưa cấu hình SMTP để gửi email tự động. Nếu bạn đã liên kết Google, hãy đăng nhập bằng Google rồi đặt mật khẩu trong Bảo mật.",
        }

    def confirm_password_reset(self, email: str, code: str, new_password: str) -> None:
        clean_email = (email or "").strip().lower()
        clean_code = (code or "").strip()
        if len(new_password or "") < 8:
            raise AuthError("Mật khẩu mới cần tối thiểu 8 ký tự.")
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT r.reset_id, r.user_id, r.code_hash, r.salt
                FROM password_resets r
                JOIN users u ON u.user_id = r.user_id
                WHERE LOWER(u.email) = ? AND r.used = 0 AND r.expires_at_utc >= ?
                ORDER BY r.reset_id DESC
                LIMIT 1
                """,
                (clean_email, now_iso),
            ).fetchone()
            if row is None or not hmac.compare_digest(_hash_password(clean_code, str(row["salt"])), str(row["code_hash"])):
                raise AuthError("Mã khôi phục không hợp lệ hoặc đã hết hạn.")
            new_salt = secrets.token_hex(16)
            new_hash = _hash_password(new_password, new_salt)
            conn.execute("UPDATE users SET password_hash = ?, salt = ? WHERE user_id = ?", (new_hash, new_salt, row["user_id"]))
            conn.execute("UPDATE password_resets SET used = 1 WHERE reset_id = ?", (row["reset_id"],))

    def create_session(self, user_id: int) -> str:
        token = secrets.token_urlsafe(24)
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO user_sessions (session_token, user_id, created_at_utc, last_seen_utc, revoked) VALUES (?, ?, ?, ?, 0)",
                (token, int(user_id), now_iso, now_iso),
            )
        return token

    def is_session_valid(self, session_token: str) -> bool:
        if not session_token:
            return False
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT revoked FROM user_sessions WHERE session_token = ?",
                (session_token,),
            ).fetchone()
            if row is None or int(row["revoked"]) != 0:
                return False
            conn.execute("UPDATE user_sessions SET last_seen_utc = ? WHERE session_token = ?", (now_iso, session_token))
        return True

    def list_sessions(self, user_id: int) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT session_token, created_at_utc, last_seen_utc, revoked FROM user_sessions WHERE user_id = ? ORDER BY created_at_utc DESC LIMIT 20",
                (int(user_id),),
            ).fetchall()
        return [
            {
                "session_id": str(r["session_token"])[:10] + "...",
                "is_revoked": bool(r["revoked"]),
                "created_at_utc": str(r["created_at_utc"]),
                "last_seen_utc": str(r["last_seen_utc"]),
            }
            for r in rows
        ]

    def revoke_session(self, session_token: str) -> None:
        if not session_token:
            return
        with self._connect() as conn:
            conn.execute("UPDATE user_sessions SET revoked = 1 WHERE session_token = ?", (session_token,))

    def revoke_other_sessions(self, user_id: int, current_session_token: str) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE user_sessions SET revoked = 1 WHERE user_id = ? AND session_token != ? AND revoked = 0",
                (int(user_id), str(current_session_token or "")),
            )
            return int(cur.rowcount)

    def get_security_overview(self, user_id: int) -> dict[str, Any]:
        uid = int(user_id)
        with self._connect() as conn:
            user_row = conn.execute(
                "SELECT password_hash, email_verified, provider FROM users WHERE user_id = ?",
                (uid,),
            ).fetchone()
            if user_row is None:
                raise AuthError("Không tìm thấy tài khoản.")
            links = conn.execute(
                "SELECT provider, provider_email, linked_at_utc FROM user_oauth_links WHERE user_id = ? ORDER BY linked_at_utc ASC",
                (uid,),
            ).fetchall()
            active_sess = conn.execute(
                "SELECT COUNT(*) FROM user_sessions WHERE user_id = ? AND revoked = 0",
                (uid,),
            ).fetchone()[0]
        return {
            "has_password": bool(str(user_row["password_hash"])),
            "primary_provider": str(user_row["provider"]),
            "email_verified": bool(user_row["email_verified"]),
            "linked_providers": [dict(r) for r in links],
            "active_sessions": int(active_sess),
        }
