"""Interchangeable LLM API client (Gemini & OpenAI-compatible) with rate limit, timeout & secret safety."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import os
from pathlib import Path
import time
from typing import Any, Mapping

import requests

from src.ai.store import redact_sensitive_text
from src.logging_utils import get_logger

logger = get_logger("hose_analytics.ai")
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ENV_PATH = PROJECT_ROOT / ".env"

_PLACEHOLDERS = {
    "",
    "your_openai_api_key",
    "your_gemini_api_key",
    "your_groq_api_key",
    "your_openrouter_api_key",
    "your_api_key",
    "changeme",
    "none",
    "null",
}

DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"
DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
DEFAULT_GROQ_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_OPENROUTER_MODEL = "meta-llama/llama-3.3-70b-instruct:free"
DEFAULT_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

AI_PROVIDER_PRESETS: dict[str, dict[str, Any]] = {
    "gemini": {
        "label_vi": "Google Gemini (Miễn phí · Khuyên dùng)",
        "label_en": "Google Gemini (Free tier · Recommended)",
        "default_model": DEFAULT_GEMINI_MODEL,
        "models": ["gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-2.0-flash"],
        "base_url": "",
        "env_var": "GEMINI_API_KEY",
        "key_url": "https://aistudio.google.com/apikey",
        "key_hint": "AIzaSy...",
        "free_tier_vi": "Miễn phí trên Google AI Studio (không cần thẻ tín dụng, hỗ trợ tiếng Việt rất tốt).",
        "free_tier_en": "Generous free tier on Google AI Studio (no credit card required).",
    },
    "groq": {
        "label_vi": "Groq Cloud (Miễn phí · Phản hồi siêu nhanh)",
        "label_en": "Groq Cloud (Free tier · Ultra-fast)",
        "default_model": DEFAULT_GROQ_MODEL,
        "models": ["openai/gpt-oss-120b", "qwen/qwen3.8-27b", "openai/gpt-oss-20b"],
        "base_url": DEFAULT_GROQ_BASE_URL,
        "env_var": "GROQ_API_KEY",
        "key_url": "https://console.groq.com/keys",
        "key_hint": "gsk_...",
        "free_tier_vi": "Miễn phí, tốc độ suy luận cực nhanh (chuẩn OpenAI API).",
        "free_tier_en": "Free tier with ultra-low latency OpenAI-compatible inference.",
    },
    "openrouter": {
        "label_vi": "OpenRouter (Có các model :free miễn phí)",
        "label_en": "OpenRouter (Free models available)",
        "default_model": DEFAULT_OPENROUTER_MODEL,
        "models": [
            "meta-llama/llama-3.3-70b-instruct:free",
            "google/gemma-3-27b-it:free",
            "qwen/qwen3-235b-a22b:free",
        ],
        "base_url": DEFAULT_OPENROUTER_BASE_URL,
        "env_var": "OPENROUTER_API_KEY",
        "key_url": "https://openrouter.ai/keys",
        "key_hint": "sk-or-v1-...",
        "free_tier_vi": "Tổng hợp nhiều mô hình mã nguồn mở có gói miễn phí (:free).",
        "free_tier_en": "Unified gateway offering multiple :free open-weight models.",
    },
    "openai": {
        "label_vi": "OpenAI (Chính hãng · Trả phí theo lượt)",
        "label_en": "OpenAI (Official · Pay-as-you-go)",
        "default_model": DEFAULT_OPENAI_MODEL,
        "models": ["gpt-4o-mini", "gpt-4.1-mini", "gpt-4o"],
        "base_url": DEFAULT_OPENAI_BASE_URL,
        "env_var": "OPENAI_API_KEY",
        "key_url": "https://platform.openai.com/api-keys",
        "key_hint": "sk-proj-...",
        "free_tier_vi": "API chính thức từ OpenAI (yêu cầu nạp credit trên platform.openai.com).",
        "free_tier_en": "Official OpenAI API (requires billing credit on platform.openai.com).",
    },
}


class LLMError(RuntimeError):
    """Raised on missing configuration, rate-limit, timeout, quota, or provider HTTP failure."""


@dataclass(frozen=True)
class AIConfig:
    provider: str  # "gemini" | "groq" | "openrouter" | "openai" | "none"
    api_key: str
    model: str
    base_url: str
    timeout_seconds: float = 20.0
    max_calls_per_minute: int = 12
    max_output_tokens: int = 1536

    @property
    def is_configured(self) -> bool:
        return bool(
            self.provider in ("gemini", "openai", "groq", "openrouter")
            and self.api_key
            and self.api_key.lower() not in _PLACEHOLDERS
        )


def _read_dotenv_map(env_path: str | Path = DEFAULT_ENV_PATH) -> dict[str, str]:
    path = Path(env_path)
    if not path.exists():
        return {}
    out: dict[str, str] = {}
    try:
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip()
            if len(v) >= 2 and v[0] == v[-1] and v[0] in ("'", '"'):
                v = v[1:-1]
            if k:
                out[k] = v
    except OSError:
        return {}
    return out


def save_ai_config_to_env(
    *,
    provider: str,
    api_key: str,
    model: str = "",
    base_url: str = "",
    env_path: str | Path = DEFAULT_ENV_PATH,
) -> AIConfig:
    """Persist user's chosen LLM provider & key to gitignored .env and current process env."""
    prov = str(provider or "gemini").strip().lower()
    if prov not in AI_PROVIDER_PRESETS:
        raise ValueError(f"Nhà cung cấp AI không hợp lệ: {provider}")
    preset = AI_PROVIDER_PRESETS[prov]
    clean_key = str(api_key or "").strip()
    if not _is_valid_key(clean_key):
        raise ValueError("API Key không hợp lệ hoặc đang để trống.")
    clean_model = str(model or preset["default_model"]).strip()
    clean_base = str(base_url or preset["base_url"]).strip().rstrip("/")
    env_var = str(preset["env_var"])

    updates = {
        "AI_PROVIDER": prov,
        env_var: clean_key,
        "AI_MODEL": clean_model,
        "AI_BASE_URL": clean_base,
    }
    path = Path(env_path)
    existing_lines: list[str] = []
    if path.exists():
        existing_lines = path.read_text(encoding="utf-8").splitlines()

    seen: set[str] = set()
    new_lines: list[str] = []
    for line in existing_lines:
        stripped = line.strip()
        if stripped and not stripped.startswith("#") and "=" in stripped:
            k = stripped.split("=", 1)[0].strip()
            if k in updates:
                new_lines.append(f"{k}={updates[k]}")
                seen.add(k)
                continue
        new_lines.append(line)
    for k, v in updates.items():
        if k not in seen:
            new_lines.append(f"{k}={v}")

    path.write_text("\n".join(new_lines).rstrip() + "\n", encoding="utf-8")
    for k, v in updates.items():
        os.environ[k] = v

    return AIConfig(
        provider=prov,
        api_key=clean_key,
        model=clean_model,
        base_url=clean_base,
    )


def clear_ai_config_from_env(env_path: str | Path = DEFAULT_ENV_PATH) -> None:
    """Remove stored external AI API keys from local .env and current process environment."""
    keys_to_clear = {
        "AI_PROVIDER",
        "AI_MODEL",
        "AI_BASE_URL",
        "AI_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "GROQ_API_KEY",
        "OPENROUTER_API_KEY",
        "OPENAI_API_KEY",
    }
    for k in keys_to_clear:
        os.environ.pop(k, None)
    path = Path(env_path)
    if not path.exists():
        return
    kept: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith("#") and "=" in stripped:
            k = stripped.split("=", 1)[0].strip()
            if k in keys_to_clear:
                continue
        kept.append(line)
    path.write_text(("\n".join(kept).rstrip() + "\n") if kept else "", encoding="utf-8")


def _read_secret_or_env(
    secrets_mapping: Mapping[str, Any] | None,
    section: str,
    key: str,
    env_names: tuple[str, ...],
    dotenv_map: Mapping[str, str] | None = None,
) -> str:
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
    if dotenv_map:
        for env in env_names:
            val = str(dotenv_map.get(env, "")).strip()
            if val:
                return val
    return ""


def _is_valid_key(val: str) -> bool:
    low = str(val or "").strip().lower()
    return bool(low and low not in _PLACEHOLDERS and not low.startswith("your_"))


def load_ai_config(
    secrets_mapping: Mapping[str, Any] | None = None,
    *,
    runtime_override: Mapping[str, Any] | None = None,
    env_path: str | Path = DEFAULT_ENV_PATH,
) -> AIConfig:
    """Resolve active LLM configuration from runtime UI override, st.secrets, env vars, or local .env."""
    if isinstance(runtime_override, Mapping):
        rt_prov = str(runtime_override.get("provider") or "").strip().lower()
        rt_key = str(runtime_override.get("api_key") or "").strip()
        if rt_prov in AI_PROVIDER_PRESETS and _is_valid_key(rt_key):
            preset = AI_PROVIDER_PRESETS[rt_prov]
            return AIConfig(
                provider=rt_prov,
                api_key=rt_key,
                model=str(runtime_override.get("model") or preset["default_model"]).strip(),
                base_url=str(runtime_override.get("base_url") or preset["base_url"]).strip().rstrip("/"),
            )

    dotenv_map = _read_dotenv_map(env_path) if os.environ else {}

    pref_provider = _read_secret_or_env(
        secrets_mapping, "ai", "provider", ("AI_PROVIDER",), dotenv_map
    ).lower()
    gemini_key = _read_secret_or_env(
        secrets_mapping, "ai", "gemini_api_key", ("GEMINI_API_KEY", "GOOGLE_API_KEY"), dotenv_map
    )
    groq_key = _read_secret_or_env(
        secrets_mapping, "ai", "groq_api_key", ("GROQ_API_KEY",), dotenv_map
    )
    openrouter_key = _read_secret_or_env(
        secrets_mapping, "ai", "openrouter_api_key", ("OPENROUTER_API_KEY",), dotenv_map
    )
    openai_key = _read_secret_or_env(
        secrets_mapping, "ai", "openai_api_key", ("OPENAI_API_KEY", "AI_API_KEY"), dotenv_map
    )
    generic_key = _read_secret_or_env(secrets_mapping, "ai", "api_key", ("AI_API_KEY",), dotenv_map)
    if not gemini_key and pref_provider == "gemini" and _is_valid_key(generic_key):
        gemini_key = generic_key
    if not groq_key and pref_provider == "groq" and _is_valid_key(generic_key):
        groq_key = generic_key
    if not openrouter_key and pref_provider == "openrouter" and _is_valid_key(generic_key):
        openrouter_key = generic_key
    if not openai_key and pref_provider in ("openai", "openai_compatible") and _is_valid_key(generic_key):
        openai_key = generic_key

    model_override = _read_secret_or_env(secrets_mapping, "ai", "model", ("AI_MODEL",), dotenv_map)
    base_url_override = _read_secret_or_env(
        secrets_mapping, "ai", "base_url", ("AI_BASE_URL", "OPENAI_BASE_URL"), dotenv_map
    )
    timeout_raw = _read_secret_or_env(secrets_mapping, "ai", "timeout_seconds", ("AI_TIMEOUT_SECONDS",), dotenv_map)
    rpm_raw = _read_secret_or_env(secrets_mapping, "ai", "max_calls_per_minute", ("AI_MAX_CALLS_PER_MINUTE",), dotenv_map)

    timeout_s = max(3.0, min(float(timeout_raw) if timeout_raw else 20.0, 60.0))
    max_rpm = max(1, min(int(rpm_raw) if rpm_raw else 12, 60))

    candidates = {
        "gemini": (gemini_key, DEFAULT_GEMINI_MODEL, ""),
        "groq": (groq_key, DEFAULT_GROQ_MODEL, DEFAULT_GROQ_BASE_URL),
        "openrouter": (openrouter_key, DEFAULT_OPENROUTER_MODEL, DEFAULT_OPENROUTER_BASE_URL),
        "openai": (openai_key, DEFAULT_OPENAI_MODEL, DEFAULT_OPENAI_BASE_URL),
    }

    norm_pref = "openai" if pref_provider == "openai_compatible" else pref_provider
    order = ([norm_pref] if norm_pref in candidates else []) + [
        p for p in ("gemini", "groq", "openrouter", "openai") if p != norm_pref
    ]
    for prov in order:
        key_val, def_model, def_base = candidates[prov]
        if _is_valid_key(key_val):
            resolved_base = "" if prov == "gemini" else (base_url_override or def_base).rstrip("/")
            return AIConfig(
                provider=prov,
                api_key=key_val,
                model=model_override or def_model,
                base_url=resolved_base,
                timeout_seconds=timeout_s,
                max_calls_per_minute=max_rpm,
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
                is_vertex_express = self.config.api_key.startswith("AQ.")
                if is_vertex_express:
                    url = (
                        f"https://aiplatform.googleapis.com/v1/publishers/google/models/"
                        f"{self.config.model}:generateContent"
                    )
                else:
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
                    "systemInstruction": {"parts": [{"text": system_prompt}]},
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
            err_detail = ""
            try:
                err_json = resp.json()
                if isinstance(err_json, dict):
                    err_obj = err_json.get("error")
                    if isinstance(err_obj, dict) and err_obj.get("message"):
                        err_detail = f" — {redact_sensitive_text(str(err_obj['message'])[:180])}"
            except Exception:
                pass
            raise LLMError(f"Xác thực API AI thất bại (HTTP {resp.status_code}){err_detail}")
        if resp.status_code >= 400:
            err_detail = ""
            try:
                err_json = resp.json()
                if isinstance(err_json, dict):
                    err_obj = err_json.get("error")
                    if isinstance(err_obj, dict) and err_obj.get("message"):
                        err_detail = f" ({redact_sensitive_text(str(err_obj['message'])[:140])})"
                    elif isinstance(err_obj, str):
                        err_detail = f" ({redact_sensitive_text(err_obj[:140])})"
            except Exception:
                pass
            safe_body = redact_sensitive_text(resp.text[:200])
            logger.warning("AI HTTP %s: %s", resp.status_code, safe_body)
            raise LLMError(f"API AI trả về lỗi HTTP {resp.status_code}{err_detail}.")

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
                max_output_tokens=256,
            )
            return True, f"Kết nối thành công ({self.config.provider.upper()} · {self.config.model} · phản hồi: {reply[:24]})."
        except LLMError as exc:
            return False, str(exc)
