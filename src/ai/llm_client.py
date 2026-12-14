"""Interchangeable LLM API client (Gemini & OpenAI-compatible) with rate limit, timeout & secret safety."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import os
import time
from typing import Any, Mapping

import requests

from src.ai.store import redact_sensitive_text
from src.logging_utils import get_logger

logger = get_logger("hose_analytics.ai")

_PLACEHOLDERS = {
    "",
    "your_openai_api_key",
    "your_gemini_api_key",
    "your_api_key",
    "changeme",
    "none",
    "null",
}

DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"
DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"


class LLMError(RuntimeError):
    """Raised on missing configuration, rate-limit, timeout, quota, or provider HTTP failure."""


@dataclass(frozen=True)
class AIConfig:
    provider: str  # "gemini" | "openai" | "none"
    api_key: str
    model: str
    base_url: str
    timeout_seconds: float = 20.0
    max_calls_per_minute: int = 12
    max_output_tokens: int = 1024

    @property
    def is_configured(self) -> bool:
        return bool(self.provider in ("gemini", "openai") and self.api_key and self.api_key.lower() not in _PLACEHOLDERS)


def _read_secret_or_env(secrets_mapping: Mapping[str, Any] | None, section: str, key: str, env_names: tuple[str, ...]) -> str:
    if secrets_mapping is not None:
        try:
            sec = secrets_mapping.get(section)
            if isinstance(sec, Mapping) and sec.get(key):
                return str(sec[key]).strip()
        except Exception:
            pass
    for env in env_names:
        val = os.environ.get(env, "").strip()
        if val:
            return val
    return ""


def _is_valid_key(val: str) -> bool:
    low = str(val or "").strip().lower()
    return bool(low and low not in _PLACEHOLDERS and not low.startswith("your_"))


def load_ai_config(secrets_mapping: Mapping[str, Any] | None = None) -> AIConfig:
    """Resolve active LLM configuration from environment variables or st.secrets (never hardcoded)."""
    pref_provider = _read_secret_or_env(
        secrets_mapping, "ai", "provider", ("AI_PROVIDER",)
    ).lower()
    gemini_key = _read_secret_or_env(
        secrets_mapping, "ai", "gemini_api_key", ("GEMINI_API_KEY", "GOOGLE_API_KEY")
    )
    openai_key = _read_secret_or_env(
        secrets_mapping, "ai", "openai_api_key", ("OPENAI_API_KEY", "AI_API_KEY")
    )
    generic_key = _read_secret_or_env(secrets_mapping, "ai", "api_key", ("AI_API_KEY",))
    if not gemini_key and pref_provider == "gemini" and _is_valid_key(generic_key):
        gemini_key = generic_key
    if not openai_key and pref_provider in ("openai", "openai_compatible") and _is_valid_key(generic_key):
        openai_key = generic_key

    model_override = _read_secret_or_env(secrets_mapping, "ai", "model", ("AI_MODEL",))
    base_url = _read_secret_or_env(
        secrets_mapping, "ai", "base_url", ("AI_BASE_URL", "OPENAI_BASE_URL")
    ) or DEFAULT_OPENAI_BASE_URL
    timeout_raw = _read_secret_or_env(secrets_mapping, "ai", "timeout_seconds", ("AI_TIMEOUT_SECONDS",))
    rpm_raw = _read_secret_or_env(secrets_mapping, "ai", "max_calls_per_minute", ("AI_MAX_CALLS_PER_MINUTE",))

    timeout_s = float(timeout_raw) if timeout_raw else 20.0
    max_rpm = int(rpm_raw) if rpm_raw else 12

    if pref_provider == "gemini" and _is_valid_key(gemini_key):
        return AIConfig(
            provider="gemini",
            api_key=gemini_key,
            model=model_override or DEFAULT_GEMINI_MODEL,
            base_url="",
            timeout_seconds=max(3.0, min(timeout_s, 60.0)),
            max_calls_per_minute=max(1, min(max_rpm, 60)),
        )
    if pref_provider in ("openai", "openai_compatible") and _is_valid_key(openai_key):
        return AIConfig(
            provider="openai",
            api_key=openai_key,
            model=model_override or DEFAULT_OPENAI_MODEL,
            base_url=base_url.rstrip("/"),
            timeout_seconds=max(3.0, min(timeout_s, 60.0)),
            max_calls_per_minute=max(1, min(max_rpm, 60)),
        )
    if _is_valid_key(gemini_key):
        return AIConfig(
            provider="gemini",
            api_key=gemini_key,
            model=model_override or DEFAULT_GEMINI_MODEL,
            base_url="",
            timeout_seconds=max(3.0, min(timeout_s, 60.0)),
            max_calls_per_minute=max(1, min(max_rpm, 60)),
        )
    if _is_valid_key(openai_key):
        return AIConfig(
            provider="openai",
            api_key=openai_key,
            model=model_override or DEFAULT_OPENAI_MODEL,
            base_url=base_url.rstrip("/"),
            timeout_seconds=max(3.0, min(timeout_s, 60.0)),
            max_calls_per_minute=max(1, min(max_rpm, 60)),
        )
    return AIConfig(
        provider="none",
        api_key="",
        model="",
        base_url="",
        timeout_seconds=timeout_s,
        max_calls_per_minute=max_rpm,
    )


class LLMClient:
    """Rate-limited, timeout-bounded REST client for Gemini and OpenAI-compatible APIs."""

    def __init__(self, config: AIConfig | None = None, *, session: requests.Session | None = None):
        self.config = config or load_ai_config()
        self.session = session or requests.Session()
        self._timestamps: deque[float] = deque()

    def _acquire_quota(self, now: float | None = None) -> None:
        ts = time.monotonic() if now is None else float(now)
        window_start = ts - 60.0
        while self._timestamps and self._timestamps[0] <= window_start:
            self._timestamps.popleft()
        if len(self._timestamps) >= int(self.config.max_calls_per_minute):
            raise LLMError(
                f"Đã chạm giới hạn tốc độ gọi AI ({self.config.max_calls_per_minute} lần/phút) để kiểm soát chi phí. Vui lòng thử lại sau ít giây."
            )
        self._timestamps.append(ts)

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        history: list[dict[str, str]] | None = None,
        max_output_tokens: int | None = None,
    ) -> str:
        """Send bounded completion request to configured LLM provider."""
        if not self.config.is_configured:
            raise LLMError("Chưa cấu hình API Key hợp lệ cho nhà cung cấp AI (GEMINI_API_KEY hoặc OPENAI_API_KEY).")

        self._acquire_quota()
        max_tok = int(max_output_tokens or self.config.max_output_tokens)
        timeout = float(self.config.timeout_seconds)

        try:
            if self.config.provider == "gemini":
                url = (
                    f"https://generativelanguage.googleapis.com/v1beta/models/"
                    f"{self.config.model}:generateContent"
                )
                contents: list[dict[str, Any]] = []
                for turn in (history or [])[-6:]:
                    role = "model" if turn.get("role") == "assistant" else "user"
                    contents.append({"role": role, "parts": [{"text": str(turn.get("content", ""))[:1500]}]})
                contents.append({"role": "user", "parts": [{"text": user_prompt}]})
                payload = {
                    "system_instruction": {"parts": [{"text": system_prompt}]},
                    "contents": contents,
                    "generationConfig": {
                        "temperature": 0.2,
                        "maxOutputTokens": max_tok,
                    },
                }
                resp = self.session.post(
                    url,
                    headers={"Content-Type": "application/json", "x-goog-api-key": self.config.api_key},
                    json=payload,
                    timeout=timeout,
                )
            else:
                url = f"{self.config.base_url}/chat/completions"
                messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
                for turn in (history or [])[-6:]:
                    r_name = "assistant" if turn.get("role") == "assistant" else "user"
                    messages.append({"role": r_name, "content": str(turn.get("content", ""))[:1500]})
                messages.append({"role": "user", "content": user_prompt})
                payload = {
                    "model": self.config.model,
                    "messages": messages,
                    "temperature": 0.2,
                    "max_tokens": max_tok,
                }
                resp = self.session.post(
                    url,
                    headers={
                        "Content-Type": "application/json",
                        "Authorization": f"Bearer {self.config.api_key}",
                    },
                    json=payload,
                    timeout=timeout,
                )
        except requests.Timeout as exc:
            logger.warning("AI request timeout (%ss)", timeout)
            raise LLMError(f"Quá thời gian chờ phản hồi từ API AI ({timeout:.0f}s).") from exc
        except requests.RequestException as exc:
            safe_msg = redact_sensitive_text(str(exc))
            logger.warning("AI network error: %s", safe_msg)
            raise LLMError("Không thể kết nối tới máy chủ API AI. Hệ thống chuyển sang phân tích nội bộ.") from exc

        if resp.status_code == 429:
            raise LLMError("API AI đã hết hạn mức (HTTP 429 Quota/Rate limit). Đang dùng bộ phân tích nội bộ.")
        if resp.status_code in (401, 403):
            raise LLMError(f"Xác thực API AI thất bại (HTTP {resp.status_code}). Vui lòng kiểm tra lại API Key.")
        if resp.status_code >= 400:
            safe_body = redact_sensitive_text(resp.text[:200])
            logger.warning("AI HTTP %s: %s", resp.status_code, safe_body)
            raise LLMError(f"API AI trả về lỗi HTTP {resp.status_code}.")

        try:
            data = resp.json()
            if self.config.provider == "gemini":
                candidates = data.get("candidates") or []
                parts = (candidates[0].get("content") or {}).get("parts") or [] if candidates else []
                text = "".join(str(p.get("text", "")) for p in parts).strip()
            else:
                choices = data.get("choices") or []
                text = str(((choices[0].get("message") or {}).get("content")) or "").strip() if choices else ""
        except Exception as exc:
            raise LLMError("Không đọc được định dạng JSON phản hồi từ API AI.") from exc

        if not text:
            raise LLMError("API AI trả về nội dung rỗng.")
        return text

    def test_connection(self) -> tuple[bool, str]:
        """Explicitly probe provider connectivity; never claims connected without live HTTP 200 verification."""
        if not self.config.is_configured:
            return False, "Chưa cấu hình khóa API (GEMINI_API_KEY hoặc OPENAI_API_KEY)."
        try:
            reply = self.generate(
                system_prompt="Reply strictly with OK.",
                user_prompt="ping",
                max_output_tokens=16,
            )
            return True, f"Kết nối thành công ({self.config.provider.upper()} · {self.config.model} · phản hồi: {reply[:24]})."
        except LLMError as exc:
            return False, str(exc)
