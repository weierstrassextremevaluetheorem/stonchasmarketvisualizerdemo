from __future__ import annotations

from typing import Any

import networkx as nx
import numpy as np
import pandas as pd

try:
    from GraphRicciCurvature.OllivierRicci import OllivierRicci
except Exception:
    OllivierRicci = None


INTERVAL_ANNUALIZATION = {
    "1d": 252,
    "1h": 1638,
    "60m": 1638,
    "30m": 3276,
    "15m": 6552,
    "5m": 19656,
    "1m": 98280,
}


def annualization_factor(interval: str) -> int:
    return INTERVAL_ANNUALIZATION.get(interval, 252)


def compute_returns(close_prices: pd.DataFrame) -> pd.DataFrame:
    returns = np.log(close_prices / close_prices.shift(1))
    returns = returns.replace([np.inf, -np.inf], np.nan)
    return returns.dropna(how="all")


def compute_rolling_volatility(returns: pd.DataFrame, window: int, interval: str) -> pd.DataFrame:
    if returns.empty:
        return pd.DataFrame()
    scaling = np.sqrt(annualization_factor(interval))
    volatility = returns.rolling(window).std() * scaling
    return volatility.replace([np.inf, -np.inf], np.nan)


def compute_indicator_frame(close_series: pd.Series) -> pd.DataFrame:
    close = pd.to_numeric(close_series, errors="coerce")
    if close.dropna().shape[0] < 30:
        return pd.DataFrame(index=close.index)

    delta = close.diff()
    gains = delta.clip(lower=0)
    losses = -delta.clip(upper=0)

    avg_gain = gains.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    avg_loss = losses.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi_14 = 100 - (100 / (1 + rs))

    ema_12 = close.ewm(span=12, adjust=False).mean()
    ema_26 = close.ewm(span=26, adjust=False).mean()
    macd = ema_12 - ema_26
    macd_signal = macd.ewm(span=9, adjust=False).mean()
    macd_hist = macd - macd_signal

    sma_20 = close.rolling(20).mean()
    stdev_20 = close.rolling(20).std()
    bb_upper = sma_20 + (2 * stdev_20)
    bb_lower = sma_20 - (2 * stdev_20)

    momentum_10 = close / close.shift(10) - 1

    indicator_frame = pd.DataFrame(
        {
            "close": close,
            "rsi_14": rsi_14,
            "macd": macd,
            "macd_signal": macd_signal,
            "macd_hist": macd_hist,
            "sma_20": sma_20,
            "bb_upper": bb_upper,
            "bb_lower": bb_lower,
            "momentum_10": momentum_10,
        }
    )
    return indicator_frame.replace([np.inf, -np.inf], np.nan)


def build_correlation_graph(returns: pd.DataFrame, threshold: float) -> nx.Graph:
    correlation = returns.corr().replace([np.inf, -np.inf], np.nan).fillna(0)
    graph = nx.Graph()

    for symbol in correlation.columns:
        graph.add_node(symbol)

    symbols = list(correlation.columns)
    for left_index, left_symbol in enumerate(symbols):
        for right_symbol in symbols[left_index + 1 :]:
            corr_value = float(correlation.loc[left_symbol, right_symbol])
            if abs(corr_value) < threshold:
                continue
            graph.add_edge(
                left_symbol,
                right_symbol,
                correlation=corr_value,
                weight=max(1e-4, 1 - abs(corr_value)),
                spring_weight=max(1e-4, abs(corr_value)),
            )

    if graph.number_of_edges() == 0 and len(symbols) > 1:
        for symbol in symbols:
            ranked = correlation.loc[symbol].drop(symbol).abs().sort_values(ascending=False)
            if ranked.empty:
                continue
            neighbor = ranked.index[0]
            corr_value = float(correlation.loc[symbol, neighbor])
            graph.add_edge(
                symbol,
                neighbor,
                correlation=corr_value,
                weight=max(1e-4, 1 - abs(corr_value)),
                spring_weight=max(1e-4, abs(corr_value)),
            )

    return graph


def _compute_proxy_curvature(graph: nx.Graph) -> nx.Graph:
    proxy_graph = graph.copy()
    for left_node, right_node, edge_data in proxy_graph.edges(data=True):
        left_neighbors = set(proxy_graph.neighbors(left_node)) - {right_node}
        right_neighbors = set(proxy_graph.neighbors(right_node)) - {left_node}
        union_neighbors = left_neighbors | right_neighbors
        if not union_neighbors:
            curvature = 0.0
        else:
            curvature = (2.0 * len(left_neighbors & right_neighbors) / len(union_neighbors)) - 1.0
        edge_data["ricciCurvature"] = float(curvature)
    return proxy_graph


def compute_ricci_curvature(graph: nx.Graph) -> tuple[nx.Graph, str]:
    if graph.number_of_edges() == 0:
        for node in graph.nodes:
            graph.nodes[node]["node_curvature"] = 0.0
        return graph, "none"

    if OllivierRicci is None:
        curved_graph = _compute_proxy_curvature(graph)
        source = "proxy"
    else:
        try:
            ricci = OllivierRicci(graph, alpha=0.5, proc=1, verbose="ERROR", weight="weight")
            ricci.compute_ricci_curvature()
            curved_graph = ricci.G
            source = "ollivier_ricci"
        except Exception:
            curved_graph = _compute_proxy_curvature(graph)
            source = "proxy"

    for node in curved_graph.nodes:
        edge_curvatures = [
            float(edge_data.get("ricciCurvature", 0.0))
            for _, _, edge_data in curved_graph.edges(node, data=True)
        ]
        curved_graph.nodes[node]["node_curvature"] = (
            float(np.mean(edge_curvatures)) if edge_curvatures else 0.0
        )
    return curved_graph, source


def graph_to_payload(graph: nx.Graph, volatility: pd.DataFrame) -> dict[str, Any]:
    if graph.number_of_nodes() == 0:
        return {"nodes": [], "edges": []}

    if graph.number_of_nodes() == 1:
        layout = {next(iter(graph.nodes)): np.array([0.0, 0.0, 0.0])}
    else:
        layout = nx.spring_layout(graph, dim=3, seed=42, weight="spring_weight")

    latest_volatility = volatility.iloc[-1] if not volatility.empty else pd.Series(dtype=float)

    nodes: list[dict[str, Any]] = []
    for node in graph.nodes:
        coordinates = layout[node]
        curvature = float(graph.nodes[node].get("node_curvature", 0.0))
        node_vol = float(latest_volatility.get(node, 0.0))
        nodes.append(
            {
                "id": node,
                "label": node,
                "x": round(float(coordinates[0]) * 8, 6),
                "y": round(float(coordinates[1]) * 8, 6),
                "z": round(float(coordinates[2]) * 8 + (curvature * 4), 6),
                "volatility": round(node_vol, 6),
                "curvature": round(curvature, 6),
            }
        )

    edges: list[dict[str, Any]] = []
    for left_node, right_node, edge_data in graph.edges(data=True):
        edges.append(
            {
                "source": left_node,
                "target": right_node,
                "correlation": round(float(edge_data.get("correlation", 0.0)), 6),
                "curvature": round(float(edge_data.get("ricciCurvature", 0.0)), 6),
            }
        )

    return {"nodes": nodes, "edges": edges}


def timeseries_records(frame: pd.DataFrame, max_rows: int = 500) -> list[dict[str, Any]]:
    if frame.empty:
        return []
    trimmed = frame.tail(max_rows)
    records: list[dict[str, Any]] = []
    for timestamp, row in trimmed.iterrows():
        record: dict[str, Any] = {"timestamp": pd.Timestamp(timestamp).isoformat()}
        for column, value in row.items():
            if pd.notna(value):
                record[str(column)] = round(float(value), 8)
        if len(record) > 1:
            records.append(record)
    return records


def build_curvature_volatility_points(
    graph: nx.Graph,
    latest_volatility: pd.Series,
    correlation_to_main: pd.Series,
) -> list[dict[str, Any]]:
    points: list[dict[str, Any]] = []
    for node in graph.nodes:
        points.append(
            {
                "symbol": node,
                "x": round(float(correlation_to_main.get(node, 0.0)), 6),
                "y": round(float(latest_volatility.get(node, 0.0)), 6),
                "z": round(float(graph.nodes[node].get("node_curvature", 0.0)), 6),
            }
        )
    return points


def compute_risk_snapshot(
    main_symbol: str,
    returns: pd.DataFrame,
    volatility: pd.DataFrame,
    graph: nx.Graph,
) -> dict[str, Any]:
    if main_symbol not in returns.columns:
        return {
            "main_symbol": main_symbol,
            "latest_volatility": 0.0,
            "latest_drawdown": 0.0,
            "average_curvature": 0.0,
            "negative_curvature_ratio": 0.0,
            "market_stress_score": 0.0,
        }

    latest_vol = 0.0
    if not volatility.empty and main_symbol in volatility.columns:
        valid_vol = volatility[main_symbol].dropna()
        if not valid_vol.empty:
            latest_vol = float(valid_vol.iloc[-1])

    cumulative = np.exp(returns[main_symbol].fillna(0).cumsum())
    rolling_peak = cumulative.cummax()
    drawdown = cumulative / rolling_peak - 1
    latest_drawdown = float(drawdown.iloc[-1]) if not drawdown.empty else 0.0

    edge_curvatures = [
        float(edge_data.get("ricciCurvature", 0.0))
        for _, _, edge_data in graph.edges(data=True)
    ]
    if edge_curvatures:
        average_curvature = float(np.mean(edge_curvatures))
        negative_curvature_ratio = float(np.mean(np.array(edge_curvatures) < 0))
    else:
        average_curvature = 0.0
        negative_curvature_ratio = 0.0

    stress_score = (
        (latest_vol * 100 * 0.42)
        + (abs(min(0.0, average_curvature)) * 100 * 0.28)
        + (negative_curvature_ratio * 100 * 0.2)
        + (abs(min(0.0, latest_drawdown)) * 100 * 0.1)
    )
    stress_score = float(np.clip(stress_score, 0, 100))

    return {
        "main_symbol": main_symbol,
        "latest_volatility": round(latest_vol, 6),
        "latest_drawdown": round(latest_drawdown, 6),
        "average_curvature": round(average_curvature, 6),
        "negative_curvature_ratio": round(negative_curvature_ratio, 6),
        "market_stress_score": round(stress_score, 4),
    }


def run_signal_backtest(
    close_prices: pd.DataFrame,
    returns: pd.DataFrame,
    main_symbol: str,
    interval: str,
    rsi_lower: float,
    rsi_upper: float,
    composite_threshold: float,
    fee_bps: float,
    slippage_bps: float,
    horizons: list[int],
) -> dict[str, Any]:
    normalized_horizons = sorted({int(horizon) for horizon in horizons if 1 <= int(horizon) <= 90})
    if not normalized_horizons:
        normalized_horizons = [1, 5, 10, 20]

    if main_symbol not in close_prices.columns or main_symbol not in returns.columns:
        return {
            "main_symbol": main_symbol,
            "config": {
                "rsi_lower": round(float(rsi_lower), 4),
                "rsi_upper": round(float(rsi_upper), 4),
                "composite_threshold": round(float(composite_threshold), 4),
                "fee_bps": round(float(fee_bps), 4),
                "slippage_bps": round(float(slippage_bps), 4),
                "horizons": normalized_horizons,
            },
            "summary": {},
            "horizon_stats": [],
            "equity_curve": [],
        }

    main_close = close_prices[main_symbol].dropna()
    main_returns = returns[main_symbol].dropna()
    if main_close.shape[0] < 80 or main_returns.shape[0] < 80:
        return {
            "main_symbol": main_symbol,
            "config": {
                "rsi_lower": round(float(rsi_lower), 4),
                "rsi_upper": round(float(rsi_upper), 4),
                "composite_threshold": round(float(composite_threshold), 4),
                "fee_bps": round(float(fee_bps), 4),
                "slippage_bps": round(float(slippage_bps), 4),
                "horizons": normalized_horizons,
            },
            "summary": {},
            "horizon_stats": [],
            "equity_curve": [],
        }

    indicators = compute_indicator_frame(main_close)
    joint = pd.concat([indicators, main_returns.rename("returns")], axis=1)
    joint = joint.replace([np.inf, -np.inf], np.nan).dropna(subset=["returns", "close"])
    if joint.shape[0] < 60:
        return {
            "main_symbol": main_symbol,
            "config": {
                "rsi_lower": round(float(rsi_lower), 4),
                "rsi_upper": round(float(rsi_upper), 4),
                "composite_threshold": round(float(composite_threshold), 4),
                "fee_bps": round(float(fee_bps), 4),
                "slippage_bps": round(float(slippage_bps), 4),
                "horizons": normalized_horizons,
            },
            "summary": {},
            "horizon_stats": [],
            "equity_curve": [],
        }

    rsi = joint["rsi_14"].fillna(50)
    rsi_signal = pd.Series(0.0, index=joint.index)
    rsi_signal[rsi <= rsi_lower] = 1.0
    rsi_signal[rsi >= rsi_upper] = -1.0

    trend_signal = pd.Series(0.0, index=joint.index)
    trend_baseline = joint["sma_20"].where(joint["sma_20"].notna(), joint["close"])
    trend_signal[joint["close"] > trend_baseline] = 1.0
    trend_signal[joint["close"] < trend_baseline] = -1.0

    macd_signal = pd.Series(0.0, index=joint.index)
    macd_signal[joint["macd"].fillna(0) > joint["macd_signal"].fillna(0)] = 1.0
    macd_signal[joint["macd"].fillna(0) < joint["macd_signal"].fillna(0)] = -1.0

    composite = (0.45 * rsi_signal) + (0.35 * trend_signal) + (0.2 * macd_signal)
    signal = pd.Series(0.0, index=joint.index)
    signal[composite >= composite_threshold] = 1.0
    signal[composite <= -composite_threshold] = -1.0

    position = signal.shift(1).fillna(0.0)
    strategy_returns_gross = position * joint["returns"]
    buy_hold_returns = joint["returns"]

    total_cost_bps = max(0.0, float(fee_bps)) + max(0.0, float(slippage_bps))
    position_change = position.diff().abs().fillna(position.abs())
    cost_returns = position_change * (total_cost_bps / 10000.0)
    strategy_returns = strategy_returns_gross - cost_returns

    strategy_equity = np.exp(strategy_returns.fillna(0.0).cumsum())
    strategy_equity_gross = np.exp(strategy_returns_gross.fillna(0.0).cumsum())
    buy_hold_equity = np.exp(buy_hold_returns.fillna(0.0).cumsum())

    annual_factor = annualization_factor(interval)
    strategy_vol = float(strategy_returns.std())
    strategy_sharpe = (
        float(np.sqrt(annual_factor) * strategy_returns.mean() / strategy_vol)
        if strategy_vol > 1e-8
        else 0.0
    )

    active_mask = signal.shift(1).fillna(0.0) != 0
    active_returns = strategy_returns[active_mask]
    hit_rate = float((active_returns > 0).mean()) if not active_returns.empty else 0.0

    strategy_dd = strategy_equity / strategy_equity.cummax() - 1
    buy_hold_dd = buy_hold_equity / buy_hold_equity.cummax() - 1

    years = max(joint.shape[0] / annual_factor, 1e-3)
    strategy_total = float(strategy_equity.iloc[-1] - 1)
    strategy_total_gross = float(strategy_equity_gross.iloc[-1] - 1)
    buy_hold_total = float(buy_hold_equity.iloc[-1] - 1)
    strategy_cagr = float((strategy_equity.iloc[-1] ** (1 / years)) - 1)
    strategy_cagr_gross = float((strategy_equity_gross.iloc[-1] ** (1 / years)) - 1)
    buy_hold_cagr = float((buy_hold_equity.iloc[-1] ** (1 / years)) - 1)

    horizon_stats: list[dict[str, Any]] = []
    for horizon in normalized_horizons:
        forward = joint["close"].shift(-horizon) / joint["close"] - 1
        aligned = pd.concat([signal, forward], axis=1).dropna()
        aligned.columns = ["signal", "forward"]
        active = aligned[aligned["signal"] != 0]
        if active.empty:
            horizon_stats.append(
                {
                    "horizon": horizon,
                    "trade_count": 0,
                    "edge": 0.0,
                    "hit_rate": 0.0,
                    "long_avg": 0.0,
                    "short_avg": 0.0,
                }
            )
            continue

        edge_series = active["signal"] * active["forward"]
        long_avg = active.loc[active["signal"] > 0, "forward"].mean()
        short_avg = active.loc[active["signal"] < 0, "forward"].mean()
        horizon_stats.append(
            {
                "horizon": horizon,
                "trade_count": int(active.shape[0]),
                "edge": round(float(edge_series.mean()), 6),
                "hit_rate": round(float((edge_series > 0).mean()), 6),
                "long_avg": round(float(long_avg) if pd.notna(long_avg) else 0.0, 6),
                "short_avg": round(float(short_avg) if pd.notna(short_avg) else 0.0, 6),
            }
        )

    equity_curve: list[dict[str, Any]] = []
    for timestamp in strategy_equity.tail(420).index:
        equity_curve.append(
            {
                "timestamp": pd.Timestamp(timestamp).isoformat(),
                "strategy": round(float(strategy_equity.loc[timestamp]), 8),
                "strategy_gross": round(float(strategy_equity_gross.loc[timestamp]), 8),
                "buy_hold": round(float(buy_hold_equity.loc[timestamp]), 8),
                "signal": int(signal.loc[timestamp]),
            }
        )

    return {
        "main_symbol": main_symbol,
        "config": {
            "rsi_lower": round(float(rsi_lower), 4),
            "rsi_upper": round(float(rsi_upper), 4),
            "composite_threshold": round(float(composite_threshold), 4),
            "fee_bps": round(float(fee_bps), 4),
            "slippage_bps": round(float(slippage_bps), 4),
            "horizons": normalized_horizons,
        },
        "summary": {
            "strategy_total_return": round(strategy_total, 6),
            "strategy_total_return_gross": round(strategy_total_gross, 6),
            "buy_hold_total_return": round(buy_hold_total, 6),
            "strategy_cagr": round(strategy_cagr, 6),
            "strategy_cagr_gross": round(strategy_cagr_gross, 6),
            "buy_hold_cagr": round(buy_hold_cagr, 6),
            "strategy_sharpe": round(strategy_sharpe, 6),
            "strategy_max_drawdown": round(float(strategy_dd.min()), 6),
            "buy_hold_max_drawdown": round(float(buy_hold_dd.min()), 6),
            "hit_rate": round(hit_rate, 6),
            "active_signals": int(active_mask.sum()),
            "turnover_events": int(position_change.sum()),
            "avg_turnover": round(float(position_change.mean()), 6),
            "total_cost_bps": round(float(total_cost_bps), 4),
            "cost_drag": round(float(strategy_total_gross - strategy_total), 6),
        },
        "horizon_stats": horizon_stats,
        "equity_curve": equity_curve,
    }
