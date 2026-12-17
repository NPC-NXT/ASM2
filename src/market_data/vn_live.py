"""Live Vietnamese HOSE real-time market data adapters (Vietcap VCI, SSI iBoard, DNSE EntradeX).

These adapters query official public read-only market endpoints of licensed
Vietnamese securities firms (no broker trading orders, no private credentials
required) and return raw payloads ready for MarketDataNormalizer.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import time
from typing import Any, Callable, Iterable, Mapping
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd

VCI_PRICE_BOARD_URL = "https://trading.vietcap.com.vn/api/price/symbols/getList"
SSI_IBOARD_STOCK_URL = "https://iboard-query.ssi.com.vn/stock/{symbol}"
SSI_IBOARD_HOSE_URL = "https://iboard-query.ssi.com.vn/stock/exchange/hose"
DNSE_CHART_OHLC_URL = "https://services.entrade.com.vn/chart-api/v2/ohlcs/stock"

DEFAULT_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)

PUBLIC_VN_PROVIDERS = ("vn_live", "vietcap", "ssi_iboard", "dnse")

DNSE_PRICE_MULTIPLIER = 1000.0  # DNSE chart-api returns prices in thousands of VND


def _http_transport(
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
        raise RuntimeError(f"Không thể kết nối máy chủ API ({type(exc.reason).__name__}).") from exc


def _pos_float(val: Any) -> float | None:
    try:
        f = float(val)
        return f if f > 0 else None
    except (TypeError, ValueError):
        return None


def _parse_vci_item(item: Mapping[str, Any]) -> dict[str, Any] | None:
    listing = item.get("listingInfo") or {}
    match = item.get("matchPrice") or {}
    bid_ask = item.get("bidAsk") or {}

    sym = str(listing.get("symbol") or match.get("symbol") or "").strip().upper()
    if not sym:
        return None

    ref_px = _pos_float(listing.get("refPrice") or match.get("referencePrice"))
    ceil_px = _pos_float(listing.get("ceiling") or match.get("ceilingPrice"))
    floor_px = _pos_float(listing.get("floor") or match.get("floorPrice"))
    match_px = _pos_float(match.get("matchPrice"))
    open_px = _pos_float(match.get("openPrice")) or match_px or ref_px
    high_px = _pos_float(match.get("highest")) or match_px or ref_px
    low_px = _pos_float(match.get("lowest")) or match_px or ref_px
    last_px = match_px or ref_px

    if last_px is None:
        return None

    vol_raw = match.get("accumulatedVolume")
    if vol_raw is None:
        vol_raw = match.get("accumulatedVolumeG1") or match.get("matchVol") or 0.0
    try:
        vol = max(0.0, float(vol_raw))
    except (TypeError, ValueError):
        vol = 0.0

    # Extract best bid/ask for optional display & timestamp verification
    ts_str = (
        match.get("time")
        or bid_ask.get("time")
        or match.get("receivedTime")
        or listing.get("receivedTime")
        or datetime.now(timezone.utc).isoformat()
    )
    session_name = str(match.get("session") or bid_ask.get("session") or "")
    has_live_match = match_px is not None

    return {
        "ticker": sym,
        "open_price": open_px,
        "high_price": high_px,
        "low_price": low_px,
        "close_price": last_px,
        "last_price": last_px,
        "ref_price": ref_px or last_px,
        "ceiling_price": ceil_px,
        "floor_price": floor_px,
        "volume": vol,
        "updated_at_utc": str(ts_str),
        "data_status": "REAL_TIME" if has_live_match else "DELAYED",
        "source": f"Vietcap (VCI Live · {session_name})" if session_name else "Vietcap (VCI Live)",
    }


def fetch_vci_quotes(
    symbols: Iterable[str],
    *,
    transport: Callable = _http_transport,
    timeout: float = 10.0,
) -> dict[str, dict[str, Any]]:
    """Fetch real-time HOSE quotes for one or many symbols from Vietcap (VCI) in one batch POST."""
    clean_syms = list(dict.fromkeys(str(s).strip().upper() for s in symbols if str(s).strip()))
    if not clean_syms:
        return {}
    headers = {
        "User-Agent": DEFAULT_UA,
        "Accept": "application/json",
        "Content-Type": "application/json",
        "Origin": "https://trading.vietcap.com.vn",
        "Referer": "https://trading.vietcap.com.vn/",
    }
    body = json.dumps({"symbols": clean_syms}).encode("utf-8")
    status, _, raw_bytes = transport("POST", VCI_PRICE_BOARD_URL, headers, body, timeout)
    if status < 200 or status >= 300:
        raise RuntimeError(f"Vietcap VCI trả HTTP {status}.")
    try:
        payload = json.loads(raw_bytes.decode("utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError("Phản hồi Vietcap VCI không phải JSON hợp lệ.") from exc
    if not isinstance(payload, list):
        raise RuntimeError("Cấu trúc phản hồi Vietcap VCI không đúng dạng danh sách.")

    out: dict[str, dict[str, Any]] = {}
    for item in payload:
        if not isinstance(item, Mapping):
            continue
        parsed = _parse_vci_item(item)
        if parsed is not None:
            out[parsed["ticker"]] = parsed
    return out


def _parse_ssi_iboard_item(rec: Mapping[str, Any]) -> dict[str, Any] | None:
    sym = str(rec.get("stockSymbol") or rec.get("symbol") or "").strip().upper()
    if not sym:
        return None
    ref_px = _pos_float(rec.get("refPrice") or rec.get("priorClosePrice"))
    ceil_px = _pos_float(rec.get("ceiling"))
    floor_px = _pos_float(rec.get("floor"))
    match_px = _pos_float(rec.get("matchedPrice"))
    last_px = match_px or ref_px
    if last_px is None:
        return None
    open_px = _pos_float(rec.get("openPrice")) or last_px
    high_px = _pos_float(rec.get("highest")) or last_px
    low_px = _pos_float(rec.get("lowest")) or last_px
    vol_raw = rec.get("nmTotalTradedQty") or rec.get("matchedVolume") or 0.0
    try:
        vol = max(0.0, float(vol_raw))
    except (TypeError, ValueError):
        vol = 0.0
    session_name = str(rec.get("session") or "")
    return {
        "ticker": sym,
        "open_price": open_px,
        "high_price": high_px,
        "low_price": low_px,
        "close_price": last_px,
        "last_price": last_px,
        "ref_price": ref_px or last_px,
        "ceiling_price": ceil_px,
        "floor_price": floor_px,
        "volume": vol,
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "data_status": "REAL_TIME" if match_px is not None else "DELAYED",
        "source": f"SSI iBoard Live ({session_name})" if session_name else "SSI iBoard Live",
    }


def fetch_ssi_iboard_quote(
    symbol: str,
    *,
    transport: Callable = _http_transport,
    timeout: float = 10.0,
) -> dict[str, Any] | None:
    """Fetch a single live HOSE stock quote from SSI iBoard public query endpoint."""
    sym = str(symbol).strip().upper()
    if not sym:
        return None
    headers = {
        "User-Agent": DEFAULT_UA,
        "Accept": "application/json",
        "Origin": "https://iboard.ssi.com.vn",
        "Referer": "https://iboard.ssi.com.vn/",
    }
    url = SSI_IBOARD_STOCK_URL.format(symbol=sym)
    status, _, raw_bytes = transport("GET", url, headers, None, timeout)
    if status < 200 or status >= 300:
        raise RuntimeError(f"SSI iBoard trả HTTP {status} cho mã {sym}.")
    try:
        payload = json.loads(raw_bytes.decode("utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError("Phản hồi SSI iBoard không phải JSON hợp lệ.") from exc
    data = payload.get("data") if isinstance(payload, Mapping) else None
    if not isinstance(data, Mapping):
        return None
    return _parse_ssi_iboard_item(data)


def fetch_ssi_iboard_batch(
    symbols: Iterable[str],
    *,
    transport: Callable = _http_transport,
    timeout: float = 12.0,
) -> dict[str, dict[str, Any]]:
    """Fetch live HOSE quotes for a set of tickers from SSI iBoard exchange snapshot."""
    target = {str(s).strip().upper() for s in symbols if str(s).strip()}
    if not target:
        return {}
    if len(target) == 1:
        sym = next(iter(target))
        one = fetch_ssi_iboard_quote(sym, transport=transport, timeout=timeout)
        return {sym: one} if one else {}

    headers = {
        "User-Agent": DEFAULT_UA,
        "Accept": "application/json",
        "Origin": "https://iboard.ssi.com.vn",
        "Referer": "https://iboard.ssi.com.vn/",
    }
    status, _, raw_bytes = transport("GET", SSI_IBOARD_HOSE_URL, headers, None, timeout)
    if status < 200 or status >= 300:
        raise RuntimeError(f"SSI iBoard HOSE trả HTTP {status}.")
    try:
        payload = json.loads(raw_bytes.decode("utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError("Phản hồi SSI iBoard HOSE không phải JSON hợp lệ.") from exc
    rows = payload.get("data") if isinstance(payload, Mapping) else None
    if not isinstance(rows, list):
        return {}
    out: dict[str, dict[str, Any]] = {}
    for rec in rows:
        if not isinstance(rec, Mapping):
            continue
        sym = str(rec.get("stockSymbol") or "").strip().upper()
        if sym in target:
            parsed = _parse_ssi_iboard_item(rec)
            if parsed:
                out[sym] = parsed
    return out


def fetch_dnse_ohlcv(
    symbol: str,
    *,
    resolution: str = "1",
    lookback_days: int = 3,
    date_from: str | None = None,
    date_to: str | None = None,
    transport: Callable = _http_transport,
    timeout: float = 10.0,
) -> pd.DataFrame:
    """Fetch real-time intraday (1, 5, 15, 60) or daily (1D) OHLCV bars from DNSE EntradeX."""
    sym = str(symbol).strip().upper()
    if not sym:
        return pd.DataFrame()
    res_clean = str(resolution or "1").strip()
    now_ts = int(time.time())

    if date_from and date_to:
        from_ts = int(pd.Timestamp(date_from, tz="UTC").timestamp())
        to_ts = int((pd.Timestamp(date_to, tz="UTC") + timedelta(days=1)).timestamp())
    else:
        days = max(1, int(lookback_days))
        from_ts = now_ts - days * 86400
        to_ts = now_ts + 300

    headers = {
        "User-Agent": DEFAULT_UA,
        "Accept": "application/json",
    }

    def _query(f_ts: int, t_ts: int) -> dict[str, Any]:
        qs = urlencode({"resolution": res_clean, "symbol": sym, "from": f_ts, "to": t_ts})
        url = f"{DNSE_CHART_OHLC_URL}?{qs}"
        status, _, raw_bytes = transport("GET", url, headers, None, timeout)
        if status < 200 or status >= 300:
            raise RuntimeError(f"DNSE Chart API trả HTTP {status} cho mã {sym}.")
        try:
            data = json.loads(raw_bytes.decode("utf-8-sig"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise RuntimeError("Phản hồi DNSE Chart API không phải JSON hợp lệ.") from exc
        return data if isinstance(data, dict) else {}

    payload = _query(from_ts, to_ts)
    ts_list = payload.get("t") or []
    # On Mondays or after multi-day holidays, widen lookback automatically so chart is never empty
    if not ts_list and not date_from:
        widen = max(lookback_days * 3, 10) if res_clean != "1D" else max(lookback_days, 180)
        payload = _query(now_ts - widen * 86400, to_ts)
        ts_list = payload.get("t") or []

    if not ts_list:
        return pd.DataFrame()

    opens = payload.get("o") or []
    highs = payload.get("h") or []
    lows = payload.get("l") or []
    closes = payload.get("c") or []
    vols = payload.get("v") or []
    n = min(len(ts_list), len(opens), len(highs), len(lows), len(closes), len(vols))
    if n <= 0:
        return pd.DataFrame()

    # Convert Unix seconds to Vietnam-aligned UTC timestamps and convert kVND -> VND
    dates_utc = pd.to_datetime(ts_list[:n], unit="s", utc=True)
    return pd.DataFrame(
        {
            "Date": dates_utc,
            "Ticker": [sym] * n,
            "Open": [round(float(x) * DNSE_PRICE_MULTIPLIER, 2) for x in opens[:n]],
            "High": [round(float(x) * DNSE_PRICE_MULTIPLIER, 2) for x in highs[:n]],
            "Low": [round(float(x) * DNSE_PRICE_MULTIPLIER, 2) for x in lows[:n]],
            "Close": [round(float(x) * DNSE_PRICE_MULTIPLIER, 2) for x in closes[:n]],
            "Volume": [max(0.0, float(x)) for x in vols[:n]],
        }
    )
