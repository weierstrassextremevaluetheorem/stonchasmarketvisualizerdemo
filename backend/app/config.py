from __future__ import annotations

from dataclasses import dataclass
from os import getenv


def _read_float(name: str, default: float) -> float:
    raw_value = getenv(name)
    if raw_value is None:
        return default
    try:
        return float(raw_value)
    except ValueError:
        return default


def _read_int(name: str, default: int) -> int:
    raw_value = getenv(name)
    if raw_value is None:
        return default
    try:
        return int(raw_value)
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    finnhub_api_key: str | None
    kalshi_api_key: str | None
    kalshi_api_url: str
    request_timeout_seconds: float
    default_refresh_seconds: int
    cache_dir: str
    cache_ttl_seconds: int
    redis_url: str | None


def get_settings() -> Settings:
    return Settings(
        finnhub_api_key=getenv("FINNHUB_API_KEY"),
        kalshi_api_key=getenv("KALSHI_API_KEY"),
        kalshi_api_url=getenv("KALSHI_API_URL", "https://trading-api.kalshi.com/trade-api/v2"),
        request_timeout_seconds=_read_float("REQUEST_TIMEOUT_SECONDS", 12.0),
        default_refresh_seconds=_read_int("DEFAULT_REFRESH_SECONDS", 30),
        cache_dir=getenv("CACHE_DIR", ".cache/market-geometry"),
        cache_ttl_seconds=_read_int("CACHE_TTL_SECONDS", 300),
        redis_url=getenv("REDIS_URL"),
    )


settings = get_settings()
