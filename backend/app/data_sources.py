from __future__ import annotations

import datetime as dt
import io
import time
from typing import Any

import pandas as pd
import requests
import yfinance as yf

from .cache_store import cache_store
from .config import settings


DEFAULT_SYMBOLS = [
    "QQQ",
    "SPY",
    "DIA",
    "IWM",
    "AAPL",
    "MSFT",
    "NVDA",
    "AMZN",
    "GOOGL",
    "META",
    "TSLA",
    "AVGO",
    "SMH",
    "SOXX",
    "XLF",
    "XLK",
    "XLE",
    "XLI",
    "XLP",
    "GLD",
    "SLV",
    "UUP",
    "TLT",
    "HYG",
    "VNQ",
    "BTC-USD",
    "ETH-USD",
    "GC=F",
    "SI=F",
    "DX-Y.NYB",
    "^VIX",
]

SYMBOL_ALIASES = {
    "S&P500": "SPY",
    "S&P 500": "SPY",
    "SP500": "SPY",
    "NASDAQ100": "QQQ",
    "NASDAQ 100": "QQQ",
    "GOLD": "GLD",
    "SILVER": "SLV",
    "US DOLLAR": "UUP",
    "USD": "UUP",
    "DXY": "DX-Y.NYB",
}

FRED_SERIES = {
    "DGS10": "UST10Y",
    "DFF": "FEDFUNDS",
    "CPIAUCSL": "CPI",
    "UNRATE": "UNEMPLOYMENT",
    "DTWEXBGS": "USD_BROAD",
    "VIXCLS": "VIX",
}

_PRICE_CACHE: dict[tuple[tuple[str, ...], int, str], tuple[float, pd.DataFrame]] = {}
_PRICE_CACHE_TTL_SECONDS = 20.0


def normalize_symbol(raw_symbol: str) -> str:
    candidate = raw_symbol.strip().upper()
    return SYMBOL_ALIASES.get(candidate, candidate)


def build_universe(main_symbol: str, requested_symbols: list[str], max_assets: int) -> list[str]:
    ordered_symbols: list[str] = []
    seen: set[str] = set()

    for symbol in [main_symbol, *requested_symbols, *DEFAULT_SYMBOLS]:
        normalized = normalize_symbol(symbol)
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        ordered_symbols.append(normalized)
        if len(ordered_symbols) >= max_assets:
            break
    return ordered_symbols


def _max_lookback_for_interval(interval: str) -> int | None:
    limits = {
        "1m": 7,
        "5m": 60,
        "15m": 60,
        "30m": 60,
        "1h": 730,
        "60m": 730,
    }
    return limits.get(interval)


def fetch_price_history(symbols: list[str], lookback_days: int, interval: str) -> pd.DataFrame:
    cache_key = (tuple(symbols), lookback_days, interval)
    now = time.time()
    cached = _PRICE_CACHE.get(cache_key)
    if cached and (now - cached[0]) <= _PRICE_CACHE_TTL_SECONDS:
        return cached[1].copy()

    persistent_key = f"{'|'.join(symbols)}::{lookback_days}::{interval}"
    persistent_cached = cache_store.get_dataframe("prices", persistent_key)
    if persistent_cached is not None and not persistent_cached.empty:
        _PRICE_CACHE[cache_key] = (now, persistent_cached.copy())
        return persistent_cached.copy()

    interval_limit = _max_lookback_for_interval(interval)
    bounded_days = min(lookback_days, interval_limit) if interval_limit else lookback_days
    period_days = max(bounded_days + 20, 45)
    period = f"{period_days}d"

    close_map: dict[str, pd.Series] = {}
    for symbol in symbols:
        try:
            frame = yf.download(
                tickers=symbol,
                period=period,
                interval=interval,
                auto_adjust=True,
                progress=False,
                prepost=False,
                threads=False,
            )
        except Exception:
            continue
        if frame is None or frame.empty:
            continue

        close_values: pd.Series | pd.DataFrame | None = None
        if "Close" in frame.columns:
            close_values = frame["Close"]
        elif isinstance(frame.columns, pd.MultiIndex):
            close_candidates = [col for col in frame.columns if col[0] == "Close"]
            if close_candidates:
                close_values = frame[close_candidates[0]]

        if close_values is None:
            continue
        if isinstance(close_values, pd.DataFrame):
            close_values = close_values.iloc[:, 0]

        series = pd.to_numeric(close_values, errors="coerce").rename(symbol)
        if series.dropna().empty:
            continue
        close_map[symbol] = series
        time.sleep(0.03)

    if not close_map:
        return pd.DataFrame()

    close_frame = pd.concat(close_map.values(), axis=1)
    close_frame.columns = list(close_map.keys())
    close_frame = close_frame.sort_index().ffill().dropna(how="all")

    minimum_points = max(12, min(40, bounded_days // 3))
    valid_symbols = [
        column
        for column in close_frame.columns
        if close_frame[column].dropna().shape[0] >= minimum_points
    ]
    if not valid_symbols:
        return pd.DataFrame()

    result = close_frame[valid_symbols]
    _PRICE_CACHE[cache_key] = (now, result.copy())
    cache_store.set_dataframe(
        "prices",
        persistent_key,
        result,
        ttl_seconds=max(30, settings.default_refresh_seconds * 3),
    )
    return result


def fetch_fred_macro(start_date: dt.date) -> pd.DataFrame:
    cache_key = f"{start_date.isoformat()}::{','.join(FRED_SERIES.keys())}"
    cached_frame = cache_store.get_dataframe("fred_macro", cache_key)
    if cached_frame is not None and not cached_frame.empty:
        return cached_frame

    macro_map: dict[str, pd.Series] = {}

    for series_id, label in FRED_SERIES.items():
        try:
            response = requests.get(
                "https://fred.stlouisfed.org/graph/fredgraph.csv",
                params={"id": series_id, "cosd": start_date.isoformat()},
                timeout=settings.request_timeout_seconds,
            )
        except requests.RequestException:
            continue
        if not response.ok:
            continue
        frame = pd.read_csv(io.StringIO(response.text))
        if frame.empty or "DATE" not in frame.columns or series_id not in frame.columns:
            continue

        frame["DATE"] = pd.to_datetime(frame["DATE"], errors="coerce")
        frame = frame.dropna(subset=["DATE"])
        values = pd.to_numeric(frame[series_id], errors="coerce")
        series = pd.Series(values.values, index=frame["DATE"], name=label).dropna()
        if series.empty:
            continue
        values = series.rename(label)
        if values.dropna().empty:
            continue
        macro_map[label] = values

    if not macro_map:
        return pd.DataFrame()

    macro_frame = pd.concat(macro_map.values(), axis=1)
    macro_frame.columns = list(macro_map.keys())
    result = macro_frame.sort_index().ffill().dropna(how="all")
    if not result.empty:
        cache_store.set_dataframe("fred_macro", cache_key, result, ttl_seconds=60 * 20)
    return result


def fetch_finnhub_sentiment(symbols: list[str]) -> dict[str, Any]:
    if not settings.finnhub_api_key:
        return {
            "available": False,
            "source": "finnhub",
            "items": [],
            "message": "FINNHUB_API_KEY missing. Sentiment feed disabled.",
        }

    cache_key = ",".join(sorted(symbols))
    cached_payload = cache_store.get_json("finnhub_sentiment", cache_key)
    if cached_payload is not None:
        return cached_payload

    payload_items: list[dict[str, Any]] = []
    for symbol in symbols:
        try:
            response = requests.get(
                "https://finnhub.io/api/v1/news-sentiment",
                params={"symbol": symbol, "token": settings.finnhub_api_key},
                timeout=settings.request_timeout_seconds,
            )
        except requests.RequestException:
            continue

        if not response.ok:
            continue
        try:
            payload = response.json()
        except ValueError:
            continue

        sentiment = payload.get("sentiment", {})
        item = {
            "symbol": symbol,
            "company_news_score": payload.get("companyNewsScore"),
            "sector_average_bullish": payload.get("sectorAverageBullishPercent"),
            "sector_average_bearish": payload.get("sectorAverageBearishPercent"),
            "bullish_percent": sentiment.get("bullishPercent"),
            "bearish_percent": sentiment.get("bearishPercent"),
            "buzz": payload.get("buzz", {}),
        }
        payload_items.append(item)
        time.sleep(0.05)

    result = {
        "available": bool(payload_items),
        "source": "finnhub",
        "items": payload_items,
    }
    cache_store.set_json("finnhub_sentiment", cache_key, result, ttl_seconds=90)
    return result


def _to_probability(raw_value: Any) -> float | None:
    if raw_value is None:
        return None
    try:
        number = float(raw_value)
    except (TypeError, ValueError):
        return None

    if number > 1:
        number /= 100.0
    if number < 0 or number > 1:
        return None
    return round(number, 4)


def _as_float(raw_value: Any) -> float | None:
    if raw_value is None:
        return None
    try:
        return float(raw_value)
    except (TypeError, ValueError):
        return None


def _kalshi_theme_from_text(text: str) -> str:
    lowered = text.lower()
    if any(token in lowered for token in ("fed", "rate", "yield", "treasury", "fomc")):
        return "Rates"
    if any(token in lowered for token in ("inflation", "cpi", "pce", "price index")):
        return "Inflation"
    if any(token in lowered for token in ("gold", "silver", "oil", "copper", "commodity")):
        return "Commodities"
    if any(token in lowered for token in ("nasdaq", "s&p", "dow", "stock", "equity", "qqq", "spy")):
        return "Equities"
    if any(token in lowered for token in ("dollar", "usd", "dxy", "fx", "eur", "yen", "currency")):
        return "FX"
    if any(token in lowered for token in ("bitcoin", "crypto", "ethereum", "btc", "eth")):
        return "Crypto"
    if any(token in lowered for token in ("election", "president", "senate", "house", "vote")):
        return "Politics"
    if any(token in lowered for token in ("war", "ceasefire", "tariff", "sanction", "geopolit")):
        return "Geopolitics"
    return "Other"


def _safe_json(response: requests.Response) -> dict[str, Any] | None:
    try:
        payload = response.json()
    except ValueError:
        return None
    if isinstance(payload, dict):
        return payload
    return None


def _enrich_kalshi_events(
    base_url: str,
    headers: dict[str, str],
    limit: int,
) -> dict[str, dict[str, Any]]:
    event_map: dict[str, dict[str, Any]] = {}
    endpoint = f"{base_url.rstrip('/')}/events"
    try:
        response = requests.get(
            endpoint,
            params={"limit": min(100, max(20, limit))},
            headers=headers,
            timeout=settings.request_timeout_seconds,
        )
    except requests.RequestException:
        return event_map

    if not response.ok:
        return event_map
    payload = _safe_json(response)
    if payload is None:
        return event_map

    raw_events = payload.get("events") or payload.get("data") or []
    if not isinstance(raw_events, list):
        return event_map

    for event in raw_events:
        if not isinstance(event, dict):
            continue
        ticker = str(event.get("ticker") or event.get("event_ticker") or "").strip()
        if not ticker:
            continue
        event_map[ticker] = {
            "event_title": str(event.get("title") or event.get("subtitle") or "").strip(),
            "event_close_time": event.get("close_time") or event.get("expiration_time"),
            "event_status": event.get("status") or event.get("state"),
        }
    return event_map


def fetch_kalshi_markets(
    keywords: list[str] | None = None,
    limit: int = 80,
    event_limit: int = 8,
) -> dict[str, Any]:
    normalized_keywords = [keyword.lower() for keyword in (keywords or []) if keyword]
    cache_key = f"{','.join(sorted(normalized_keywords))}:{limit}:{event_limit}"
    cached_payload = cache_store.get_json("kalshi_markets", cache_key)
    if cached_payload is not None:
        return cached_payload

    headers = {"accept": "application/json"}
    if settings.kalshi_api_key:
        headers["Authorization"] = f"Bearer {settings.kalshi_api_key}"

    candidate_urls = [
        settings.kalshi_api_url.rstrip("/"),
        "https://trading-api.kalshi.com/trade-api/v2",
        "https://api.elections.kalshi.com/trade-api/v2",
    ]

    visited: set[str] = set()
    for base_url in candidate_urls:
        if not base_url or base_url in visited:
            continue
        visited.add(base_url)
        endpoint = f"{base_url}/markets"

        try:
            response = requests.get(
                endpoint,
                params={"limit": limit},
                headers=headers,
                timeout=settings.request_timeout_seconds,
            )
        except requests.RequestException:
            continue

        if not response.ok:
            continue
        payload = _safe_json(response)
        if payload is None:
            continue

        event_map = _enrich_kalshi_events(base_url, headers, limit)

        raw_markets = payload.get("markets") or payload.get("data") or []
        if not isinstance(raw_markets, list):
            continue

        parsed_markets: list[dict[str, Any]] = []
        for market in raw_markets:
            if not isinstance(market, dict):
                continue

            ticker = str(market.get("ticker") or market.get("market_ticker") or "").strip()
            title = str(market.get("title") or market.get("subtitle") or "").strip()
            subtitle = str(market.get("subtitle") or "").strip()
            event_ticker = str(market.get("event_ticker") or market.get("eventTicker") or "").strip()
            event_details = event_map.get(event_ticker, {})
            event_title = str(
                market.get("event_title")
                or market.get("eventTitle")
                or event_details.get("event_title")
                or ""
            ).strip()
            text_blob = f"{ticker} {title}".lower()
            if normalized_keywords and not any(word in text_blob for word in normalized_keywords):
                continue

            yes_probability = _to_probability(
                market.get("yes_bid")
                or market.get("yes_ask")
                or market.get("yes_price")
                or market.get("yes_bid_price")
                or market.get("yes_ask_price")
                or market.get("last_price")
                or market.get("last_trade_price")
            )

            volume = _as_float(market.get("volume") or market.get("volume_24h"))
            liquidity = _as_float(market.get("liquidity") or market.get("open_interest"))

            text_for_theme = f"{ticker} {title} {subtitle} {event_title}"
            theme = _kalshi_theme_from_text(text_for_theme)
            parsed_markets.append(
                {
                    "symbol": f"KALSHI:{ticker}" if ticker else "KALSHI:UNKNOWN",
                    "ticker": ticker,
                    "title": title,
                    "subtitle": subtitle,
                    "theme": theme,
                    "event_ticker": event_ticker,
                    "event_title": event_title,
                    "yes_probability": yes_probability,
                    "volume": volume,
                    "liquidity": liquidity,
                    "close_time": market.get("close_time") or market.get("expiration_time"),
                    "status": market.get("status") or market.get("state"),
                    "open_time": market.get("open_time"),
                }
            )

        parsed_markets.sort(
            key=lambda item: (
                0 if item.get("liquidity") is None else item.get("liquidity"),
                0 if item.get("volume") is None else item.get("volume"),
            ),
            reverse=True,
        )

        event_bucket: dict[str, dict[str, Any]] = {}
        theme_bucket: dict[str, dict[str, Any]] = {}
        for market in parsed_markets:
            event_key = market.get("event_ticker") or market.get("event_title") or market.get("theme")
            event_key = str(event_key)
            if event_key not in event_bucket:
                event_bucket[event_key] = {
                    "event": event_key,
                    "event_title": market.get("event_title") or market.get("event_ticker") or "",
                    "theme": market.get("theme"),
                    "market_count": 0,
                    "avg_yes_probability": 0.0,
                    "avg_liquidity": 0.0,
                    "avg_volume": 0.0,
                    "tickers": [],
                }
            row = event_bucket[event_key]
            row["market_count"] += 1
            row["tickers"].append(market.get("ticker"))

            probability = market.get("yes_probability")
            liquidity = market.get("liquidity")
            volume = market.get("volume")

            if probability is not None:
                row["avg_yes_probability"] += float(probability)
            if liquidity is not None:
                row["avg_liquidity"] += float(liquidity)
            if volume is not None:
                row["avg_volume"] += float(volume)

            theme = str(market.get("theme") or "Other")
            if theme not in theme_bucket:
                theme_bucket[theme] = {
                    "theme": theme,
                    "market_count": 0,
                    "avg_yes_probability": 0.0,
                    "dispersion": 0.0,
                }
            theme_row = theme_bucket[theme]
            theme_row["market_count"] += 1
            if probability is not None:
                theme_row["avg_yes_probability"] += float(probability)
                theme_row["dispersion"] += abs(float(probability) - 0.5)

        events_overlay: list[dict[str, Any]] = []
        for event in event_bucket.values():
            count = max(1, int(event["market_count"]))
            events_overlay.append(
                {
                    "event": event["event"],
                    "event_title": event["event_title"],
                    "theme": event["theme"],
                    "market_count": count,
                    "avg_yes_probability": round(float(event["avg_yes_probability"]) / count, 6),
                    "avg_liquidity": round(float(event["avg_liquidity"]) / count, 3),
                    "avg_volume": round(float(event["avg_volume"]) / count, 3),
                    "sample_tickers": [ticker for ticker in event["tickers"][:5] if ticker],
                }
            )

        events_overlay.sort(
            key=lambda item: (
                item.get("market_count", 0),
                item.get("avg_volume", 0),
                item.get("avg_liquidity", 0),
            ),
            reverse=True,
        )

        theme_overlay: list[dict[str, Any]] = []
        for theme in theme_bucket.values():
            count = max(1, int(theme["market_count"]))
            average_probability = float(theme["avg_yes_probability"]) / count
            dispersion = float(theme["dispersion"]) / count
            theme_overlay.append(
                {
                    "theme": theme["theme"],
                    "market_count": count,
                    "avg_yes_probability": round(average_probability, 6),
                    "confidence": round(dispersion * 2, 6),
                    "risk_bias": round((average_probability - 0.5) * 2, 6),
                }
            )

        theme_overlay.sort(
            key=lambda item: (item.get("market_count", 0), abs(item.get("risk_bias", 0))),
            reverse=True,
        )

        result = {
            "available": True,
            "source": base_url,
            "markets": parsed_markets[:20],
            "event_overlay": events_overlay[: max(2, min(event_limit, 16))],
            "theme_overlay": theme_overlay[:10],
            "focus_keywords": normalized_keywords,
        }
        cache_store.set_json("kalshi_markets", cache_key, result, ttl_seconds=90)
        return result

    result = {
        "available": False,
        "source": "kalshi",
        "markets": [],
        "event_overlay": [],
        "theme_overlay": [],
        "focus_keywords": normalized_keywords,
        "message": "Kalshi feed unavailable or authentication required.",
    }
    cache_store.set_json("kalshi_markets", cache_key, result, ttl_seconds=90)
    return result
