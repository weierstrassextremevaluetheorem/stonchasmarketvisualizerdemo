# Backend - Market Geometry API

## Run

```bash
python -m pip install -r requirements.txt
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Optional:

```bash
python -m pip install -r requirements-optional.txt
```

If optional Ricci dependency is unavailable, the API falls back to a proxy curvature implementation.

## Environment

Copy `.env.example` to `.env` and configure as needed.

```env
FINNHUB_API_KEY=
KALSHI_API_KEY=
KALSHI_API_URL=https://trading-api.kalshi.com/trade-api/v2
REQUEST_TIMEOUT_SECONDS=12
DEFAULT_REFRESH_SECONDS=30
CACHE_DIR=.cache/market-geometry
CACHE_TTL_SECONDS=300
REDIS_URL=
```

Cache behavior:
- Filesystem cache works by default.
- If `REDIS_URL` is present and `redis` is installed, Redis is used as a hot cache layer.

## Endpoints

- `GET /api/health`
- `GET /api/defaults`
- `POST /api/analyze`
- `WS /ws/live`

`/api/analyze` supports toggles for:
- `include_macro`, `include_sentiment`, `include_kalshi`, `include_backtest`
- `kalshi_keywords` and `kalshi_event_limit` for event-aware overlays
- backtest tuning: `backtest_rsi_lower`, `backtest_rsi_upper`, `backtest_composite_threshold`, `backtest_fee_bps`, `backtest_slippage_bps`, `backtest_horizons`
