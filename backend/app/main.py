from __future__ import annotations

import asyncio
import datetime as dt

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from .config import settings
from .models import AnalyzeRequest
from .service import get_defaults, run_full_analysis


load_dotenv()

app = FastAPI(
    title="Market Geometry API",
    version="0.1.0",
    description="Interactive stock analysis API with Ricci curvature and connectivity ML.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
async def root() -> dict[str, str]:
    return {"message": "Market Geometry API is running."}


@app.get("/api/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "timestamp": dt.datetime.now(dt.timezone.utc).isoformat()}


@app.get("/api/defaults")
async def defaults() -> dict[str, object]:
    return get_defaults()


@app.post("/api/analyze")
async def analyze(request: AnalyzeRequest) -> dict[str, object]:
    try:
        return run_full_analysis(request)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except Exception as error:
        raise HTTPException(status_code=500, detail=f"Analysis failed: {error}") from error


def _parse_bool(value: str | None, default: bool) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_symbols(value: str | None) -> list[str]:
    if not value:
        return []
    return [item.strip().upper() for item in value.split(",") if item.strip()]


def _parse_keywords(value: str | None) -> list[str]:
    if not value:
        return []
    return [item.strip().lower() for item in value.split(",") if item.strip()]


def _parse_horizons(value: str | None) -> list[int]:
    if not value:
        return [1, 5, 10, 20]
    parsed: list[int] = []
    for token in value.split(","):
        item = token.strip()
        if not item:
            continue
        try:
            parsed.append(int(item))
        except ValueError:
            continue
    return parsed


@app.websocket("/ws/live")
async def live_updates(websocket: WebSocket) -> None:
    await websocket.accept()
    params = websocket.query_params

    try:
        request = AnalyzeRequest(
            main_symbol=params.get("main_symbol", "QQQ"),
            symbols=_parse_symbols(params.get("symbols")),
            lookback_days=int(params.get("lookback_days", "365")),
            interval=params.get("interval", "1d"),
            rolling_window=int(params.get("rolling_window", "30")),
            correlation_threshold=float(params.get("correlation_threshold", "0.45")),
            include_macro=_parse_bool(params.get("include_macro"), True),
            include_sentiment=_parse_bool(params.get("include_sentiment"), True),
            include_kalshi=_parse_bool(params.get("include_kalshi"), False),
            include_backtest=_parse_bool(params.get("include_backtest"), True),
            backtest_rsi_lower=float(params.get("backtest_rsi_lower", "35")),
            backtest_rsi_upper=float(params.get("backtest_rsi_upper", "65")),
            backtest_composite_threshold=float(params.get("backtest_composite_threshold", "0.3")),
            backtest_fee_bps=float(params.get("backtest_fee_bps", "2")),
            backtest_slippage_bps=float(params.get("backtest_slippage_bps", "2")),
            backtest_horizons=_parse_horizons(params.get("backtest_horizons")),
            kalshi_keywords=_parse_keywords(params.get("kalshi_keywords")),
            kalshi_event_limit=int(params.get("kalshi_event_limit", "8")),
            max_assets=int(params.get("max_assets", "35")),
            refresh_seconds=int(
                params.get("refresh_seconds", str(settings.default_refresh_seconds))
            ),
        )
    except Exception as error:
        await websocket.send_json({"error": f"Invalid websocket parameters: {error}"})
        await websocket.close(code=1003)
        return

    refresh_seconds = request.refresh_seconds
    try:
        while True:
            payload = run_full_analysis(request)
            payload.setdefault("meta", {})["live"] = True
            await websocket.send_json(payload)
            await asyncio.sleep(refresh_seconds)
    except WebSocketDisconnect:
        return
    except Exception as error:
        await websocket.send_json({"error": f"Live analysis failed: {error}"})
        await websocket.close(code=1011)
