"""Rate-limited REST & WebSocket market data clients (SSI FastConnect & Vietstock adapters)."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
import threading
import time
from typing import Any, Callable, Iterable, Mapping
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd

from src.data.providers.ssi import SSIClient, SSIConfig, SSIDataError
from src.logging_utils import get_logger
from src.market_data.cache import redact_secrets
from src.market_data.normalizer import MarketDataNormalizer
from src.market_data.vn_live import (
    PUBLIC_VN_PROVIDERS,
    fetch_dnse_ohlcv,
    fetch_ssi_iboard_batch,
    fetch_ssi_iboard_quote,
    fetch_vci_quotes,
)

logger = get_logger("hose_analytics.market_clients")


class MarketClientError(RuntimeError):
    """Safe-to-surface API connectivity, credential, quota, or payload error."""


def _is_placeholder(val: str) -> bool:
    up = (val or "").strip().upper()
    return (not up) or up.startswith("YOUR_") or up.startswith("<") or "PLACEHOLDER" in up


def resolve_provider_credentials(
    provider: str = "ssi",
    secrets_mapping: Mapping[str, Any] | None = None,
    env: Mapping[str, str] | None = None,
) -> dict[str, str] | None:
    """Resolve provider API credentials strictly from environment or Streamlit secrets."""
    values = env if env is not None else os.environ
    prov = str(provider).strip().lower()
    sec_section: Mapping[str, Any] = {}
    if secrets_mapping is not None:
        try:
            raw_sec = secrets_mapping.get(prov) or secrets_mapping.get("market_data", {}).get(prov)
            if isinstance(raw_sec, Mapping):
                sec_section = raw_sec
        except Exception:
            sec_section = {}

    if prov == "ssi":
        key = str(values.get("SSI_API_KEY") or sec_section.get("api_key") or "").strip()
        secret = str(values.get("SSI_API_SECRET") or sec_section.get("api_secret") or "").strip()
        base_url = str(values.get("SSI_BASE_URL") or sec_section.get("base_url") or "https://api.ssi.com.vn").strip()
        ws_url = str(values.get("SSI_WS_URL") or sec_section.get("ws_url") or "").strip()
        if _is_placeholder(key) or _is_placeholder(secret):
            return None
        return {"provider": "ssi", "api_key": key, "api_secret": secret, "base_url": base_url, "ws_url": ws_url}

    if prov == "vietstock":
        key = str(values.get("VIETSTOCK_API_KEY") or sec_section.get("api_key") or "").strip()
        secret = str(values.get("VIETSTOCK_API_SECRET") or sec_section.get("api_secret") or "").strip()
        base_url = str(values.get("VIETSTOCK_BASE_URL") or sec_section.get("base_url") or "").strip()
        ws_url = str(values.get("VIETSTOCK_WS_URL") or sec_section.get("ws_url") or "").strip()
        if _is_placeholder(key) or not base_url:
            return None
        return {"provider": "vietstock", "api_key": key, "api_secret": secret, "base_url": base_url, "ws_url": ws_url}

    raise MarketClientError(f"Nhà cung cấp không được hỗ trợ: {provider}")


class RateLimiter:
    """Thread-safe sliding-window rate limiter to protect API quotas."""

    def __init__(self, max_calls_per_minute: int = 30, min_interval_seconds: float = 0.25):
        self.max_calls_per_minute = max(1, int(max_calls_per_minute))
        self.min_interval_seconds = max(0.0, float(min_interval_seconds))
        self._calls: deque[float] = deque()
        self._lock = threading.Lock()

    def acquire(self, *, now: float | None = None) -> None:
        ts = time.monotonic() if now is None else float(now)
        with self._lock:
            while self._calls and (ts - self._calls[0]) >= 60.0:
                self._calls.popleft()
            if len(self._calls) >= self.max_calls_per_minute:
                raise MarketClientError(
                    f"Đã chạm giới hạn an toàn {self.max_calls_per_minute} request/phút. Vui lòng thử lại sau."
                )
            if self._calls and (ts - self._calls[-1]) < self.min_interval_seconds:
                raise MarketClientError("Tần suất gọi API quá nhanh; đã tạm chặn để bảo vệ quota.")
            self._calls.append(ts)

    @property
    def calls_in_window(self) -> int:
        with self._lock:
            return len(self._calls)


def _default_transport(
    method: str,
    url: str,
    headers: Mapping[str, str],
    body: bytes | None,
    timeout: float,
) -> tuple[int, Mapping[str, str], bytes]:
    req = Request(url, data=body, headers=dict(headers), method=method)
    try:
        with urlopen(req, timeout=timeout) as resp:
            return resp.status, dict(resp.headers.items()), resp.read()
    except HTTPError as exc:
        return exc.code, dict(exc.headers.items()) if exc.headers else {}, exc.read()
    except URLError as exc:
        raise MarketClientError(f"Không thể kết nối máy chủ API ({type(exc.reason).__name__}).") from exc


@dataclass(frozen=True)
class RESTClientConfig:
    provider: str
    api_key: str
    api_secret: str = ""
    base_url: str = "https://api.ssi.com.vn"
    quote_path: str = "/api/v3/data/quote"
    timeout_seconds: float = 15.0
    max_calls_per_minute: int = 30
    min_interval_seconds: float = 0.25
    claims_realtime: bool = False  # True only when provider license confirms real-time streaming entitlement


class RESTMarketDataClient:
    """Official REST API client supporting SSI FastConnect and Vietstock adapters with rate limiting."""

    def __init__(
        self,
        config: RESTClientConfig | None = None,
        *,
        transport: Callable = _default_transport,
        normalizer: MarketDataNormalizer | None = None,
        rate_limiter: RateLimiter | None = None,
    ):
        self.config = config
        self._transport = transport
        self.normalizer = normalizer or MarketDataNormalizer()
        self.rate_limiter = rate_limiter or RateLimiter(
            max_calls_per_minute=config.max_calls_per_minute if config else 30,
            min_interval_seconds=config.min_interval_seconds if config else 0.25,
        )
        self._ssi_client: SSIClient | None = None

    @property
    def is_configured(self) -> bool:
        if not self.config:
            return False
        if self.config.provider in PUBLIC_VN_PROVIDERS:
            return True
        return not _is_placeholder(self.config.api_key)

    @property
    def is_public_live(self) -> bool:
        return bool(self.config and self.config.provider in PUBLIC_VN_PROVIDERS)

    @classmethod
    def for_public_vn(
        cls,
        provider: str = "vn_live",
        *,
        transport: Callable = _default_transport,
    ) -> "RESTMarketDataClient":
        """Build a keyless live Vietnamese brokerage REST client (Vietcap VCI / SSI iBoard / DNSE)."""
        prov = str(provider or "vn_live").strip().lower()
        if prov not in PUBLIC_VN_PROVIDERS:
            raise MarketClientError(f"Nguồn dữ liệu công khai không hỗ trợ: {provider}")
        cfg = RESTClientConfig(
            provider=prov,
            api_key="PUBLIC_VN_LIVE",
            api_secret="",
            base_url="https://trading.vietcap.com.vn",
            timeout_seconds=12.0,
            max_calls_per_minute=60,
            min_interval_seconds=0.15,
            claims_realtime=True,
        )
        return cls(cfg, transport=transport)

    @classmethod
    def from_environment(
        cls,
        provider: str = "ssi",
        secrets_mapping: Mapping[str, Any] | None = None,
        env: Mapping[str, str] | None = None,
        *,
        transport: Callable = _default_transport,
        claims_realtime: bool = False,
    ) -> "RESTMarketDataClient":
        creds = resolve_provider_credentials(provider, secrets_mapping=secrets_mapping, env=env)
        if creds is None:
            return cls(None, transport=transport)
        cfg = RESTClientConfig(
            provider=creds["provider"],
            api_key=creds["api_key"],
            api_secret=creds.get("api_secret", ""),
            base_url=creds["base_url"],
            claims_realtime=claims_realtime,
        )
        return cls(cfg, transport=transport)

    def _secret_values(self) -> tuple[str, ...]:
        if not self.config:
            return ()
        return (self.config.api_key, self.config.api_secret)

    def _ensure_ssi(self) -> SSIClient:
        if not self.is_configured or self.config is None:
            raise MarketClientError("Chưa cấu hình API Key/Secret cho nguồn dữ liệu thị trường.")
        if self._ssi_client is None:
            ssi_cfg = SSIConfig(
                api_key=self.config.api_key,
                api_secret=self.config.api_secret,
                base_url=self.config.base_url,
                timeout_seconds=self.config.timeout_seconds,
            )
            self._ssi_client = SSIClient(ssi_cfg, transport=self._transport)
        if not self._ssi_client._access_token:
            self.rate_limiter.acquire()
            try:
                self._ssi_client.authenticate()
            except SSIDataError as exc:
                raise MarketClientError(redact_secrets(str(exc), self._secret_values())) from exc
        return self._ssi_client

    def fetch_historical_ohlcv(
        self,
        ticker: str,
        date_from: str,
        date_to: str,
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        if not self.is_configured or self.config is None:
            raise MarketClientError("Chưa cấu hình API Key cho REST client.")
        sym = str(ticker).strip().upper()
        if not sym:
            raise MarketClientError("Mã cổ phiếu không được để trống.")

        if self.config.provider in PUBLIC_VN_PROVIDERS:
            self.rate_limiter.acquire()
            try:
                raw_df = fetch_dnse_ohlcv(
                    sym,
                    resolution="1D",
                    date_from=date_from,
                    date_to=date_to,
                    transport=self._transport,
                    timeout=self.config.timeout_seconds,
                )
            except RuntimeError as exc:
                raise MarketClientError(str(exc)) from exc
            norm_df, audit = self.normalizer.normalize_ohlcv(
                raw_df,
                source="DNSE EntradeX Chart API",
                data_status="REAL_TIME",
                is_live_verified=True,
                market_mode="REAL_MARKET_DATA",
            )
            return norm_df, audit

        if self.config.provider == "ssi":
            client = self._ensure_ssi()
            self.rate_limiter.acquire()
            try:
                raw_df, meta = client.fetch_ohlcv(sym, date_from, date_to)
            except SSIDataError as exc:
                raise MarketClientError(redact_secrets(str(exc), self._secret_values())) from exc
            norm_df, audit = self.normalizer.normalize_ohlcv(
                raw_df,
                source="SSI FastConnect REST",
                data_status="HISTORICAL",
                is_live_verified=False,
                market_mode="REAL_MARKET_DATA",
            )
            return norm_df, {**meta, **audit}

        # Vietstock or generic REST JSON OHLC endpoint
        self.rate_limiter.acquire()
        url = (
            self.config.base_url.rstrip("/")
            + "/ohlcv?"
            + urlencode({"symbol": sym, "from": date_from, "to": date_to})
        )
        headers = {"Accept": "application/json", "X-API-Key": self.config.api_key}
        status, _, raw_bytes = self._transport("GET", url, headers, None, self.config.timeout_seconds)
        if status < 200 or status >= 300:
            raise MarketClientError(f"{self.config.provider} REST trả HTTP {status}.")
        try:
            payload = json.loads(raw_bytes.decode("utf-8-sig"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise MarketClientError("Phản hồi JSON từ REST API không hợp lệ.") from exc
        rows = payload.get("data", payload) if isinstance(payload, dict) else payload
        frame = pd.DataFrame(rows if isinstance(rows, list) else [])
        norm_df, audit = self.normalizer.normalize_ohlcv(
            frame,
            source=f"{self.config.provider.title()} REST",
            data_status="HISTORICAL",
            is_live_verified=False,
            market_mode="REAL_MARKET_DATA",
        )
        return norm_df, audit

    def fetch_intraday_ohlcv(
        self,
        ticker: str,
        *,
        resolution: str = "1",
        lookback_days: int = 3,
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        """Fetch live intraday (1m/5m/15m/1H) or daily (1D) OHLCV candles from DNSE EntradeX."""
        sym = str(ticker).strip().upper()
        if not sym:
            raise MarketClientError("Mã cổ phiếu không được để trống.")
        self.rate_limiter.acquire()
        timeout = self.config.timeout_seconds if self.config else 12.0
        try:
            raw_df = fetch_dnse_ohlcv(
                sym,
                resolution=resolution,
                lookback_days=lookback_days,
                transport=self._transport,
                timeout=timeout,
            )
        except RuntimeError as exc:
            raise MarketClientError(str(exc)) from exc
        norm_df, audit = self.normalizer.normalize_ohlcv(
            raw_df,
            source=f"DNSE EntradeX ({resolution})",
            data_status="REAL_TIME",
            is_live_verified=True,
            market_mode="REAL_MARKET_DATA",
        )
        return norm_df, audit

    def fetch_quotes_batch(self, tickers: Iterable[str]) -> list[dict[str, Any]]:
        """Fetch live quotes for many HOSE tickers in one batch call (Vietcap VCI with SSI iBoard failover)."""
        syms = list(dict.fromkeys(str(t).strip().upper() for t in tickers if str(t).strip()))
        if not syms or not self.is_configured or self.config is None:
            return []
        prov = self.config.provider
        if prov not in PUBLIC_VN_PROVIDERS:
            return [self.fetch_quote(s) for s in syms]

        self.rate_limiter.acquire()
        raw_map: dict[str, dict[str, Any]] = {}
        err_msgs: list[str] = []

        if prov in ("vn_live", "vietcap"):
            try:
                raw_map = fetch_vci_quotes(syms, transport=self._transport, timeout=self.config.timeout_seconds)
            except RuntimeError as exc:
                err_msgs.append(str(exc))
                if prov == "vietcap":
                    raise MarketClientError(str(exc)) from exc

        if prov == "ssi_iboard" or (prov == "vn_live" and len(raw_map) < max(1, len(syms) // 2)):
            try:
                ssi_map = fetch_ssi_iboard_batch(syms, transport=self._transport, timeout=self.config.timeout_seconds)
                for k, v in ssi_map.items():
                    raw_map.setdefault(k, v)
            except RuntimeError as exc:
                err_msgs.append(str(exc))
                if not raw_map:
                    raise MarketClientError("; ".join(err_msgs)) from exc

        if prov == "dnse":
            # Build latest quote from DNSE 1m candles for each requested ticker (typically 1-5 tickers)
            for s in syms:
                bars, _ = self.fetch_intraday_ohlcv(s, resolution="1", lookback_days=3)
                if not bars.empty:
                    last = bars.iloc[-1]
                    raw_map[s] = {
                        "ticker": s,
                        "open_price": float(bars.iloc[0]["Open"]),
                        "high_price": float(bars["High"].max()),
                        "low_price": float(bars["Low"].min()),
                        "close_price": float(last["Close"]),
                        "last_price": float(last["Close"]),
                        "ref_price": float(bars.iloc[0]["Open"]),
                        "volume": float(bars["Volume"].sum()),
                        "updated_at_utc": pd.Timestamp(last["Date"]).isoformat(),
                        "data_status": "REAL_TIME",
                        "source": "DNSE EntradeX Live",
                    }

        out: list[dict[str, Any]] = []
        for s in syms:
            rec = raw_map.get(s)
            if rec is None:
                continue
            out.append(
                self.normalizer.normalize_quote(
                    rec,
                    source=str(rec.get("source") or prov.upper()),
                    data_status=str(rec.get("data_status") or "REAL_TIME"),
                    is_live_verified=bool(self.config.claims_realtime),
                    market_mode="REAL_MARKET_DATA",
                )
            )
        return out

    def fetch_quote(self, ticker: str) -> dict[str, Any]:
        if not self.is_configured or self.config is None:
            raise MarketClientError("Chưa cấu hình API Key cho REST quote.")
        sym = str(ticker).strip().upper()
        if not sym:
            raise MarketClientError("Mã cổ phiếu không được để trống.")

        if self.config.provider in PUBLIC_VN_PROVIDERS:
            if self.config.provider == "ssi_iboard":
                self.rate_limiter.acquire()
                try:
                    rec = fetch_ssi_iboard_quote(sym, transport=self._transport, timeout=self.config.timeout_seconds)
                except RuntimeError as exc:
                    raise MarketClientError(str(exc)) from exc
                if not rec:
                    return self.normalizer.unavailable_quote(sym, source="SSI iBoard Live")
                return self.normalizer.normalize_quote(
                    rec,
                    source=str(rec.get("source") or "SSI iBoard Live"),
                    data_status=str(rec.get("data_status") or "REAL_TIME"),
                    is_live_verified=True,
                    market_mode="REAL_MARKET_DATA",
                )
            batch = self.fetch_quotes_batch([sym])
            if batch:
                return batch[0]
            return self.normalizer.unavailable_quote(sym, source=f"{self.config.provider.upper()} Live")

        headers = {"Accept": "application/json"}
        if self.config.provider in PUBLIC_VN_PROVIDERS:
            self.rate_limiter.acquire()
            try:
                raw_df = fetch_dnse_ohlcv(
                    sym,
                    resolution="1D",
                    date_from=date_from,
                    date_to=date_to,
                    transport=self._transport,
                    timeout=self.config.timeout_seconds,
                )
            except RuntimeError as exc:
                raise MarketClientError(str(exc)) from exc
            norm_df, audit = self.normalizer.normalize_ohlcv(
                raw_df,
                source="DNSE EntradeX Chart API",
                data_status="REAL_TIME",
                is_live_verified=True,
                market_mode="REAL_MARKET_DATA",
            )
            return norm_df, audit

        if self.config.provider == "ssi":
            client = self._ensure_ssi()
            headers["Authorization"] = f"Bearer {client._access_token}"
        else:
            headers["X-API-Key"] = self.config.api_key

        self.rate_limiter.acquire()
        url = self.config.base_url.rstrip("/") + self.config.quote_path + "?" + urlencode({"symbol": sym})
        status, _, raw_bytes = self._transport("GET", url, headers, None, self.config.timeout_seconds)
        if status < 200 or status >= 300:
            raise MarketClientError(f"REST quote trả HTTP {status} cho mã {sym}.")
        try:
            payload = json.loads(raw_bytes.decode("utf-8-sig"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise MarketClientError("Quote payload không phải JSON hợp lệ.") from exc

        record = payload.get("data", payload) if isinstance(payload, dict) else payload
        if isinstance(record, list):
            record = record[0] if record else {}
        if not isinstance(record, Mapping) or not record:
            return self.normalizer.unavailable_quote(sym, source=f"{self.config.provider.upper()} REST")

        claimed = str(record.get("data_status") or ("REAL_TIME" if self.config.claims_realtime else "DELAYED"))
        return self.normalizer.normalize_quote(
            {"ticker": sym, **dict(record)},
            source=f"{self.config.provider.upper()} REST",
            data_status=claimed,
            is_live_verified=bool(self.config.claims_realtime),
            market_mode="REAL_MARKET_DATA",
        )


class StreamingMarketDataClient:
    """WebSocket / Streaming market feed client with honest status tracking and zero fake ticks."""

    def __init__(
        self,
        *,
        ws_url: str = "",
        normalizer: MarketDataNormalizer | None = None,
        claims_realtime: bool = False,
    ):
        self.ws_url = (ws_url or "").strip()
        self.normalizer = normalizer or MarketDataNormalizer()
        self.claims_realtime = bool(claims_realtime)
        self.status: str = "DISCONNECTED"
        self.last_heartbeat_utc: str | None = None
        self.last_error: str | None = None
        self._buffer: deque[dict[str, Any]] = deque(maxlen=500)
        self._lock = threading.Lock()

    def connect(self, *, token_or_key: str = "") -> str:
        """Mark WebSocket readiness; never marks REAL_TIME without an active live verified stream."""
        if not self.ws_url:
            self.status = "DISCONNECTED"
            self.last_error = "Chưa cấu hình WebSocket URL từ nhà cung cấp dữ liệu."
            return self.status
        if _is_placeholder(token_or_key):
            self.status = "DISCONNECTED"
            self.last_error = "Thiếu API Key/Token hợp lệ để mở kết nối WebSocket."
            return self.status
        try:
            import websockets  # noqa: F401
        except ImportError:
            self.status = "DEGRADED"
            self.last_error = "Thư viện websockets chưa khả dụng; dùng REST polling fallback."
            return self.status
        # Live socket handshake happens asynchronously when a session stream is started.
        self.status = "READY_TO_STREAM"
        self.last_error = None
        return self.status

    def disconnect(self, reason: str | None = None) -> None:
        self.status = "DISCONNECTED"
        self.last_error = reason

    def ingest_tick(self, raw_tick: Mapping[str, Any], *, is_live_verified: bool | None = None) -> dict[str, Any]:
        """Validate & normalize an incoming WebSocket message into the tick buffer."""
        verified = self.claims_realtime if is_live_verified is None else bool(is_live_verified)
        claimed = str(raw_tick.get("data_status") or ("REAL_TIME" if verified else "DELAYED"))
        quote = self.normalizer.normalize_quote(
            raw_tick,
            source=str(raw_tick.get("source") or "WebSocket Stream"),
            data_status=claimed,
            is_live_verified=verified,
            market_mode="REAL_MARKET_DATA",
        )
        self.last_heartbeat_utc = datetime.now(timezone.utc).isoformat()
        if quote["is_supported"]:
            self.status = "CONNECTED"
            self.last_error = None
        with self._lock:
            self._buffer.append(quote)
        return quote

    def drain_ticks(self) -> list[dict[str, Any]]:
        with self._lock:
            items = list(self._buffer)
            self._buffer.clear()
        return items
