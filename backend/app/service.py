from __future__ import annotations

import datetime as dt
from typing import Any

import pandas as pd

from .analytics import (
    build_correlation_graph,
    build_curvature_volatility_points,
    compute_indicator_frame,
    compute_returns,
    compute_ricci_curvature,
    compute_risk_snapshot,
    compute_rolling_volatility,
    graph_to_payload,
    run_signal_backtest,
    timeseries_records,
)
from .data_sources import (
    DEFAULT_SYMBOLS,
    build_universe,
    fetch_finnhub_sentiment,
    fetch_fred_macro,
    fetch_kalshi_markets,
    fetch_price_history,
)
from .ml_model import rank_connected_assets
from .models import AnalyzeRequest


def _select_network_symbols(returns: pd.DataFrame, main_symbol: str, max_assets: int) -> list[str]:
    if returns.empty:
        return []
    if main_symbol not in returns.columns:
        return list(returns.columns[:max_assets])
    ranking = returns.corrwith(returns[main_symbol]).abs().sort_values(ascending=False)
    return ranking.head(max_assets).index.tolist()


def _kalshi_keywords(main_symbol: str) -> list[str]:
    symbol = main_symbol.upper()
    if symbol in {"QQQ", "SPY", "IWM", "DIA"}:
        return ["recession", "inflation", "fed", "nasdaq", "s&p", "tech"]
    if symbol in {"GLD", "GC=F"}:
        return ["gold", "inflation", "dollar", "fed", "rates"]
    if symbol in {"SLV", "SI=F"}:
        return ["silver", "metals", "dollar", "manufacturing"]
    if symbol in {"UUP", "DX-Y.NYB"}:
        return ["dollar", "fx", "fed", "rates"]
    return ["fed", "inflation", "recession"]


def _merge_keywords(default_keywords: list[str], custom_keywords: list[str]) -> list[str]:
    merged: list[str] = []
    seen: set[str] = set()
    for keyword in [*custom_keywords, *default_keywords]:
        token = keyword.strip().lower()
        if not token or token in seen:
            continue
        seen.add(token)
        merged.append(token)
    return merged[:12]


def _kalshi_overlay_signal(kalshi: dict[str, Any]) -> dict[str, Any]:
    if not kalshi.get("available"):
        return {
            "available": False,
            "top_event": None,
            "top_theme": None,
            "risk_bias": 0.0,
            "confidence": 0.0,
        }

    top_event = None
    top_theme = None
    event_overlay = kalshi.get("event_overlay", [])
    if isinstance(event_overlay, list) and event_overlay:
        top_event = event_overlay[0]

    theme_overlay = kalshi.get("theme_overlay", [])
    if isinstance(theme_overlay, list) and theme_overlay:
        top_theme = theme_overlay[0]

    risk_bias = 0.0
    confidence = 0.0
    if isinstance(top_theme, dict):
        risk_bias = float(top_theme.get("risk_bias", 0.0))
        confidence = float(top_theme.get("confidence", 0.0))

    return {
        "available": True,
        "top_event": top_event,
        "top_theme": top_theme,
        "risk_bias": round(risk_bias, 6),
        "confidence": round(confidence, 6),
    }


def _to_latest_map(frame: pd.DataFrame) -> dict[str, float]:
    if frame.empty:
        return {}
    latest_row = frame.dropna(how="all").tail(1)
    if latest_row.empty:
        return {}
    latest_values = latest_row.iloc[0]
    return {
        str(column): round(float(value), 6)
        for column, value in latest_values.items()
        if pd.notna(value)
    }


def _make_suggestions(payload: dict[str, Any]) -> list[str]:
    suggestions: list[str] = []
    risk = payload.get("risk_snapshot", {})
    stress = float(risk.get("market_stress_score", 0.0))
    avg_curvature = float(risk.get("average_curvature", 0.0))

    if stress >= 70:
        suggestions.append(
            "Stress score is elevated. Consider reducing leverage or adding hedges (GLD, TLT, or options protection)."
        )
    if avg_curvature < -0.05:
        suggestions.append(
            "Network curvature is negative. Monitor bridge assets in the 3D graph since contagion risk is concentrated there."
        )

    ml_assets = payload.get("ml_connectivity", {}).get("ranked_assets", [])
    if len(ml_assets) > 4:
        top = ", ".join(asset["symbol"] for asset in ml_assets[1:4])
        suggestions.append(
            f"Top linked assets to {payload.get('meta', {}).get('main_symbol')}: {top}. Use these as validation assets for tactical trades."
        )

    if payload.get("kalshi", {}).get("available"):
        suggestions.append(
            "Kalshi probabilities are available. Compare macro event odds with volatility spikes for early risk regime detection."
        )
        overlay = payload.get("kalshi_overlay", {})
        top_theme = overlay.get("top_theme")
        if isinstance(top_theme, dict):
            suggestions.append(
                f"Kalshi theme signal: {top_theme.get('theme')} bias={top_theme.get('risk_bias')} confidence={top_theme.get('confidence')}."
            )
    else:
        suggestions.append(
            "Enable Kalshi API credentials for prediction market overlays and richer cross-asset context."
        )

    if payload.get("sentiment", {}).get("available"):
        suggestions.append(
            "Sentiment feed is active. Use sentiment divergence versus price trend as a secondary confirmation filter."
        )

    backtest_summary = payload.get("backtest", {}).get("summary", {})
    strategy_total = float(backtest_summary.get("strategy_total_return", 0.0))
    buy_hold_total = float(backtest_summary.get("buy_hold_total_return", 0.0))
    if strategy_total and buy_hold_total:
        if strategy_total > buy_hold_total:
            suggestions.append(
                "Backtest strategy outperformed buy/hold in the sampled period; try stress-testing fees/slippage for robustness."
            )
        else:
            suggestions.append(
                "Backtest underperformed buy/hold; tune RSI thresholds and composite threshold before relying on signals."
            )

    return suggestions[:6]


def get_defaults() -> dict[str, Any]:
    return {
        "main_symbol": "QQQ",
        "symbols": DEFAULT_SYMBOLS[:20],
        "lookback_days": 365,
        "interval": "1d",
        "rolling_window": 30,
        "correlation_threshold": 0.45,
        "include_backtest": True,
        "backtest_rsi_lower": 35,
        "backtest_rsi_upper": 65,
        "backtest_composite_threshold": 0.3,
        "backtest_fee_bps": 2,
        "backtest_slippage_bps": 2,
        "backtest_horizons": [1, 5, 10, 20],
        "kalshi_keywords": [],
        "kalshi_event_limit": 8,
        "max_assets": 35,
    }


def run_full_analysis(request: AnalyzeRequest) -> dict[str, Any]:
    universe = build_universe(request.main_symbol, request.symbols, request.max_assets)
    close_prices = fetch_price_history(
        symbols=universe,
        lookback_days=request.lookback_days,
        interval=request.interval,
    )
    if close_prices.empty or close_prices.shape[1] < 2:
        raise ValueError("Insufficient market data. Try a larger lookback or fewer intraday constraints.")

    main_symbol = request.main_symbol
    notes: list[str] = []
    if main_symbol not in close_prices.columns:
        main_symbol = close_prices.columns[0]
        notes.append(
            f"Requested main symbol '{request.main_symbol}' had insufficient data, switched to '{main_symbol}'."
        )

    returns = compute_returns(close_prices)
    if returns.empty:
        raise ValueError("Could not compute returns from downloaded prices.")

    volatility = compute_rolling_volatility(returns, request.rolling_window, request.interval)

    indicator_symbols: list[str] = []
    for symbol in [main_symbol, "QQQ", "SPY", "GLD", "SLV", "UUP", "DX-Y.NYB"]:
        if symbol in close_prices.columns and symbol not in indicator_symbols:
            indicator_symbols.append(symbol)

    indicators: dict[str, list[dict[str, Any]]] = {}
    for symbol in indicator_symbols:
        indicator_frame = compute_indicator_frame(close_prices[symbol])
        indicators[symbol] = timeseries_records(indicator_frame, max_rows=320)

    volatility_columns: list[str] = []
    if main_symbol in returns.columns:
        corr_rank = returns.corrwith(returns[main_symbol]).abs().sort_values(ascending=False).index.tolist()
    else:
        corr_rank = returns.columns.tolist()

    for symbol in [main_symbol, "QQQ", "SPY", "GLD", "SLV", "UUP", "DX-Y.NYB", "^VIX", *corr_rank]:
        if symbol in volatility.columns and symbol not in volatility_columns:
            volatility_columns.append(symbol)
        if len(volatility_columns) >= 14:
            break

    volatility_curve = timeseries_records(volatility[volatility_columns], max_rows=500)

    macro_levels = pd.DataFrame()
    macro_returns = pd.DataFrame()
    if request.include_macro:
        start_date = (close_prices.index.min() - pd.Timedelta(days=5)).date()
        macro_levels = fetch_fred_macro(start_date)
        if not macro_levels.empty:
            macro_returns = macro_levels.pct_change().replace([float("inf"), float("-inf")], pd.NA)
            macro_returns = macro_returns.dropna(how="all")

    sentiment = (
        fetch_finnhub_sentiment([main_symbol, "QQQ", "SPY", "GLD", "SLV", "UUP"])
        if request.include_sentiment
        else {"available": False, "source": "finnhub", "items": [], "message": "disabled"}
    )

    kalshi_focus_keywords = _merge_keywords(_kalshi_keywords(main_symbol), request.kalshi_keywords)
    kalshi = (
        fetch_kalshi_markets(
            keywords=kalshi_focus_keywords,
            limit=request.kalshi_event_limit * 15,
            event_limit=request.kalshi_event_limit,
        )
        if request.include_kalshi
        else {
            "available": False,
            "source": "kalshi",
            "markets": [],
            "event_overlay": [],
            "theme_overlay": [],
            "focus_keywords": kalshi_focus_keywords,
            "message": "disabled",
        }
    )

    network_symbols = _select_network_symbols(returns, main_symbol, request.max_assets)
    network_returns = returns[network_symbols].dropna(how="all")
    network_volatility = volatility[network_symbols] if not volatility.empty else pd.DataFrame()

    graph = build_correlation_graph(network_returns, request.correlation_threshold)
    curved_graph, curvature_source = compute_ricci_curvature(graph)
    network_payload = graph_to_payload(curved_graph, network_volatility)
    network_payload["curvature_source"] = curvature_source

    latest_network_vol = (
        network_volatility.iloc[-1] if not network_volatility.empty else pd.Series(dtype=float)
    )
    corr_to_main = (
        network_returns.corrwith(network_returns[main_symbol])
        if main_symbol in network_returns.columns
        else pd.Series(dtype=float)
    )
    curvature_scatter = build_curvature_volatility_points(
        curved_graph,
        latest_volatility=latest_network_vol,
        correlation_to_main=corr_to_main,
    )

    ml_payload = rank_connected_assets(
        returns=network_returns,
        main_symbol=main_symbol,
        macro_returns=macro_returns,
        kalshi_data=kalshi,
    )

    risk_snapshot = compute_risk_snapshot(main_symbol, returns, volatility, curved_graph)
    backtest_payload = (
        run_signal_backtest(
            close_prices,
            returns,
            main_symbol=main_symbol,
            interval=request.interval,
            rsi_lower=request.backtest_rsi_lower,
            rsi_upper=request.backtest_rsi_upper,
            composite_threshold=request.backtest_composite_threshold,
            fee_bps=request.backtest_fee_bps,
            slippage_bps=request.backtest_slippage_bps,
            horizons=request.backtest_horizons,
        )
        if request.include_backtest
        else {
            "main_symbol": main_symbol,
            "summary": {},
            "horizon_stats": [],
            "equity_curve": [],
        }
    )

    kalshi_overlay = _kalshi_overlay_signal(kalshi)

    payload = {
        "meta": {
            "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
            "main_symbol": main_symbol,
            "input_symbols": universe,
            "loaded_symbols": close_prices.columns.tolist(),
            "data_points": int(close_prices.shape[0]),
            "lookback_days": request.lookback_days,
            "interval": request.interval,
            "rolling_window": request.rolling_window,
            "kalshi_focus_keywords": kalshi_focus_keywords,
            "backtest_horizons": request.backtest_horizons,
            "notes": notes,
        },
        "volatility_curve": volatility_curve,
        "indicators": indicators,
        "network_3d": network_payload,
        "curvature_scatter_3d": curvature_scatter,
        "risk_snapshot": risk_snapshot,
        "ml_connectivity": ml_payload,
        "backtest": backtest_payload,
        "macro": {
            "available": not macro_levels.empty,
            "series": timeseries_records(macro_levels, max_rows=280),
            "latest": _to_latest_map(macro_levels),
        },
        "sentiment": sentiment,
        "kalshi": kalshi,
        "kalshi_overlay": kalshi_overlay,
    }
    payload["suggestions"] = _make_suggestions(payload)
    return payload
