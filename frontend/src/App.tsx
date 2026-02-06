import { Suspense, lazy, useCallback, useEffect, useMemo, useState, type FormEvent } from "react";
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import { buildLiveWebSocketUrl, fetchDefaults, runAnalysis } from "./api";
import type { AnalysisResponse, AnalyzeRequest, ConnectivityAsset, Interval, NetworkEdge, NetworkNode } from "./types";
import "./App.css";

const DEFAULT_REQUEST: AnalyzeRequest = {
  main_symbol: "QQQ",
  symbols: ["QQQ", "SPY", "GLD", "SLV", "UUP", "AAPL", "MSFT", "NVDA"],
  lookback_days: 365,
  interval: "1d",
  rolling_window: 30,
  correlation_threshold: 0.45,
  include_macro: true,
  include_sentiment: true,
  include_kalshi: false,
  include_backtest: true,
  backtest_rsi_lower: 35,
  backtest_rsi_upper: 65,
  backtest_composite_threshold: 0.3,
  backtest_fee_bps: 2,
  backtest_slippage_bps: 2,
  backtest_horizons: [1, 5, 10, 20],
  kalshi_keywords: ["fed", "inflation", "nasdaq"],
  kalshi_event_limit: 8,
  max_assets: 35,
  refresh_seconds: 30,
};

const LINE_COLORS = [
  "#f7a630",
  "#44c2c7",
  "#f45f3b",
  "#66ab5c",
  "#f6d55c",
  "#88a1ff",
  "#db7f67",
  "#73d2de",
  "#ff9f1c",
  "#7bc950",
];

const INTERVAL_OPTIONS: Interval[] = ["1d", "1h", "60m", "30m", "15m", "5m", "1m"];

const ForceGraph3D = lazy(() => import("react-force-graph-3d"));
const Plot = lazy(() => import("react-plotly.js"));

function parseSymbols(rawValue: string): string[] {
  return rawValue
    .split(",")
    .map((token) => token.trim().toUpperCase())
    .filter((token) => token.length > 0);
}

function parseKeywords(rawValue: string): string[] {
  return rawValue
    .split(",")
    .map((token) => token.trim().toLowerCase())
    .filter((token) => token.length > 0)
    .slice(0, 12);
}

function parseHorizons(rawValue: string): number[] {
  const parsed = rawValue
    .split(",")
    .map((token) => Number(token.trim()))
    .filter((value) => Number.isFinite(value))
    .map((value) => Math.round(value))
    .filter((value) => value >= 1 && value <= 90);
  const unique = Array.from(new Set(parsed)).sort((a, b) => a - b);
  if (unique.length === 0) {
    return [1, 5, 10, 20];
  }
  return unique.slice(0, 8);
}

function formatTimestamp(value: string): string {
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) {
    return value;
  }
  return date.toLocaleDateString(undefined, { month: "short", day: "numeric" });
}

function numberValue(value: unknown): number {
  if (typeof value === "number") {
    return value;
  }
  if (typeof value === "string") {
    const parsed = Number(value);
    if (!Number.isNaN(parsed)) {
      return parsed;
    }
  }
  return 0;
}

function curvatureColor(curvature: number): string {
  if (curvature < -0.25) {
    return "#b5442f";
  }
  if (curvature < 0) {
    return "#db8b2f";
  }
  if (curvature < 0.2) {
    return "#43a9ba";
  }
  return "#49b870";
}

function riskLabel(score: number): string {
  if (score >= 70) {
    return "High";
  }
  if (score >= 45) {
    return "Moderate";
  }
  return "Low";
}

function App() {
  const [request, setRequest] = useState<AnalyzeRequest>(DEFAULT_REQUEST);
  const [symbolInput, setSymbolInput] = useState(DEFAULT_REQUEST.symbols.join(", "));
  const [kalshiKeywordInput, setKalshiKeywordInput] = useState(
    DEFAULT_REQUEST.kalshi_keywords.join(", "),
  );
  const [backtestHorizonInput, setBacktestHorizonInput] = useState(
    DEFAULT_REQUEST.backtest_horizons.join(", "),
  );
  const [data, setData] = useState<AnalysisResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [indicatorSymbol, setIndicatorSymbol] = useState(DEFAULT_REQUEST.main_symbol);
  const [liveMode, setLiveMode] = useState(false);
  const [socketStatus, setSocketStatus] = useState("idle");
  const [viewportWidth, setViewportWidth] = useState(window.innerWidth);

  const requestPayload = useMemo<AnalyzeRequest>(() => {
    const symbols = parseSymbols(symbolInput);
    const resolvedSymbols = symbols.length > 0 ? symbols : [request.main_symbol];
    const kalshiKeywords = parseKeywords(kalshiKeywordInput);
    const backtestHorizons = parseHorizons(backtestHorizonInput);
    return {
      ...request,
      symbols: resolvedSymbols,
      kalshi_keywords: kalshiKeywords,
      backtest_horizons: backtestHorizons,
    };
  }, [request, symbolInput, kalshiKeywordInput, backtestHorizonInput]);

  const executeAnalysis = useCallback(async (payload: AnalyzeRequest): Promise<void> => {
    setLoading(true);
    setError(null);
    try {
      const response = await runAnalysis(payload);
      setData(response);
      setIndicatorSymbol(response.meta.main_symbol);
    } catch (runError) {
      const message = runError instanceof Error ? runError.message : "Analysis request failed.";
      setError(message);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    const onResize = (): void => {
      setViewportWidth(window.innerWidth);
    };
    window.addEventListener("resize", onResize);
    return () => {
      window.removeEventListener("resize", onResize);
    };
  }, []);

  useEffect(() => {
    let cancelled = false;

    const bootstrap = async (): Promise<void> => {
      try {
        const defaults = await fetchDefaults();
        if (cancelled) {
          return;
        }
        const mergedRequest: AnalyzeRequest = {
          ...DEFAULT_REQUEST,
          ...defaults,
          main_symbol: defaults.main_symbol ?? DEFAULT_REQUEST.main_symbol,
          symbols:
            Array.isArray(defaults.symbols) && defaults.symbols.length > 0
              ? defaults.symbols
              : DEFAULT_REQUEST.symbols,
          interval: (defaults.interval as Interval | undefined) ?? DEFAULT_REQUEST.interval,
          kalshi_keywords:
            Array.isArray(defaults.kalshi_keywords) && defaults.kalshi_keywords.length > 0
              ? defaults.kalshi_keywords
              : DEFAULT_REQUEST.kalshi_keywords,
          backtest_horizons:
            Array.isArray(defaults.backtest_horizons) && defaults.backtest_horizons.length > 0
              ? defaults.backtest_horizons.map((value) => Number(value)).filter((value) => Number.isFinite(value))
              : DEFAULT_REQUEST.backtest_horizons,
        };
        setRequest(mergedRequest);
        setSymbolInput(mergedRequest.symbols.join(", "));
        setKalshiKeywordInput(mergedRequest.kalshi_keywords.join(", "));
        setBacktestHorizonInput(mergedRequest.backtest_horizons.join(", "));
        await executeAnalysis(mergedRequest);
      } catch {
        if (cancelled) {
          return;
        }
        setBacktestHorizonInput(DEFAULT_REQUEST.backtest_horizons.join(", "));
        await executeAnalysis(DEFAULT_REQUEST);
      }
    };

    void bootstrap();
    return () => {
      cancelled = true;
    };
  }, [executeAnalysis]);

  useEffect(() => {
    if (!liveMode) {
      setSocketStatus("idle");
      return;
    }

    setSocketStatus("connecting");
    const socket = new WebSocket(buildLiveWebSocketUrl(requestPayload));

    socket.onopen = () => {
      setSocketStatus("live");
    };

    socket.onclose = () => {
      setSocketStatus("closed");
    };

    socket.onerror = () => {
      setSocketStatus("error");
    };

    socket.onmessage = (event) => {
      try {
        const payload = JSON.parse(event.data) as AnalysisResponse | { error: string };
        if ("error" in payload) {
          setError(payload.error);
          return;
        }
        setData(payload);
        setIndicatorSymbol(payload.meta.main_symbol);
        setError(null);
      } catch {
        setError("Failed to decode live websocket payload.");
      }
    };

    return () => {
      socket.close();
    };
  }, [liveMode, requestPayload]);

  useEffect(() => {
    if (!data) {
      return;
    }
    const availableSymbols = Object.keys(data.indicators);
    if (availableSymbols.length === 0) {
      return;
    }
    if (!availableSymbols.includes(indicatorSymbol)) {
      setIndicatorSymbol(availableSymbols[0]);
    }
  }, [data, indicatorSymbol]);

  const graphWidth = Math.max(320, Math.min(980, viewportWidth - 120));

  const volatilityData = useMemo(() => {
    return (data?.volatility_curve ?? []).map((point) => ({
      ...point,
      timestamp_label:
        typeof point.timestamp === "string" ? formatTimestamp(point.timestamp) : String(point.timestamp),
    }));
  }, [data]);

  const volatilityKeys = useMemo(() => {
    const firstPoint = data?.volatility_curve[0];
    if (!firstPoint) {
      return [];
    }
    return Object.keys(firstPoint)
      .filter((key) => key !== "timestamp")
      .slice(0, 8);
  }, [data]);

  const indicatorSeries = useMemo(() => {
    return (data?.indicators[indicatorSymbol] ?? []).map((point) => ({
      ...point,
      timestamp_label:
        typeof point.timestamp === "string" ? formatTimestamp(point.timestamp) : String(point.timestamp),
    }));
  }, [data, indicatorSymbol]);

  const networkGraph = useMemo(() => {
    return {
      nodes: data?.network_3d.nodes ?? [],
      links: data?.network_3d.edges ?? [],
    };
  }, [data]);

  const connectivityRows = useMemo<ConnectivityAsset[]>(() => {
    return (data?.ml_connectivity.ranked_assets ?? []).slice(0, 15);
  }, [data]);

  const macroLatest = useMemo(() => {
    return Object.entries(data?.macro.latest ?? {});
  }, [data]);

  const backtestCurve = useMemo(() => {
    return (data?.backtest.equity_curve ?? []).map((point) => ({
      ...point,
      timestamp_label:
        typeof point.timestamp === "string" ? formatTimestamp(point.timestamp) : String(point.timestamp),
    }));
  }, [data]);

  const backtestSummary = useMemo(() => {
    return data?.backtest.summary ?? {};
  }, [data]);

  const backtestHorizon = useMemo(() => {
    return data?.backtest.horizon_stats ?? [];
  }, [data]);

  const kalshiEvents = useMemo(() => {
    return (data?.kalshi.event_overlay ?? []).slice(0, 6);
  }, [data]);

  const kalshiThemes = useMemo(() => {
    return (data?.kalshi.theme_overlay ?? []).slice(0, 5);
  }, [data]);

  const handleSubmit = (event: FormEvent<HTMLFormElement>): void => {
    event.preventDefault();
    void executeAnalysis(requestPayload);
  };

  const statusScore = data?.risk_snapshot.market_stress_score ?? 0;
  const statusVolatility = data?.risk_snapshot.latest_volatility ?? 0;
  const statusCurvature = data?.risk_snapshot.average_curvature ?? 0;
  const statusRisk = riskLabel(statusScore);

  return (
    <div className="app-shell">
      <header className="hero">
        <div>
          <h1>Market Geometry Workbench</h1>
          <p>
            QQQ + S&amp;P 500 analysis with live volatility curves, Ricci curvature topology, and ML-based
            connectivity ranking.
          </p>
        </div>
        <div className="hero-stats">
          <div className="stat-card">
            <span>Stress Score</span>
            <strong>{statusScore.toFixed(1)}</strong>
            <small>{statusRisk} regime</small>
          </div>
          <div className="stat-card">
            <span>Ann. Volatility</span>
            <strong>{(statusVolatility * 100).toFixed(2)}%</strong>
            <small>{data?.risk_snapshot.main_symbol ?? request.main_symbol}</small>
          </div>
          <div className="stat-card">
            <span>Avg Curvature</span>
            <strong>{statusCurvature.toFixed(4)}</strong>
            <small>{data?.network_3d.curvature_source ?? "pending"}</small>
          </div>
        </div>
      </header>

      <section className="panel">
        <form onSubmit={handleSubmit}>
          <div className="control-grid">
            <label>
              Main Symbol
              <input
                value={request.main_symbol}
                onChange={(event) =>
                  setRequest((prev) => ({ ...prev, main_symbol: event.target.value.toUpperCase() }))
                }
                placeholder="QQQ"
              />
            </label>

            <label>
              Interval
              <select
                value={request.interval}
                onChange={(event) =>
                  setRequest((prev) => ({ ...prev, interval: event.target.value as Interval }))
                }
              >
                {INTERVAL_OPTIONS.map((interval) => (
                  <option key={interval} value={interval}>
                    {interval}
                  </option>
                ))}
              </select>
            </label>

            <label>
              Lookback Days
              <input
                type="number"
                min={30}
                max={3650}
                value={request.lookback_days}
                onChange={(event) =>
                  setRequest((prev) => ({ ...prev, lookback_days: Number(event.target.value) || 365 }))
                }
              />
            </label>

            <label>
              Rolling Window
              <input
                type="number"
                min={5}
                max={250}
                value={request.rolling_window}
                onChange={(event) =>
                  setRequest((prev) => ({ ...prev, rolling_window: Number(event.target.value) || 30 }))
                }
              />
            </label>

            <label>
              Correlation Threshold
              <input
                type="number"
                min={0.05}
                max={0.99}
                step={0.01}
                value={request.correlation_threshold}
                onChange={(event) =>
                  setRequest((prev) => ({
                    ...prev,
                    correlation_threshold: Number(event.target.value) || 0.45,
                  }))
                }
              />
            </label>

            <label>
              Refresh Seconds
              <input
                type="number"
                min={5}
                max={300}
                value={request.refresh_seconds}
                onChange={(event) =>
                  setRequest((prev) => ({ ...prev, refresh_seconds: Number(event.target.value) || 30 }))
                }
              />
            </label>

            <label>
              Kalshi Event Limit
              <input
                type="number"
                min={2}
                max={16}
                value={request.kalshi_event_limit}
                onChange={(event) =>
                  setRequest((prev) => ({
                    ...prev,
                    kalshi_event_limit: Math.max(2, Math.min(16, Number(event.target.value) || 8)),
                  }))
                }
              />
            </label>
          </div>

          <label className="symbol-list-label">
            Symbol Universe (comma separated)
            <textarea
              rows={2}
              value={symbolInput}
              onChange={(event) => setSymbolInput(event.target.value)}
              placeholder="QQQ, SPY, GLD, SLV, UUP, AAPL, MSFT"
            />
          </label>

          <label className="symbol-list-label">
            Kalshi Focus Keywords (comma separated)
            <textarea
              rows={2}
              value={kalshiKeywordInput}
              onChange={(event) => setKalshiKeywordInput(event.target.value)}
              placeholder="fed, inflation, nasdaq, recession, rates"
            />
          </label>

          <div className="backtest-settings">
            <h3>Backtest Settings</h3>
            <div className="backtest-control-grid">
              <label>
                RSI Lower
                <input
                  type="number"
                  min={5}
                  max={49}
                  step={1}
                  value={request.backtest_rsi_lower}
                  onChange={(event) =>
                    setRequest((prev) => ({
                      ...prev,
                      backtest_rsi_lower: Math.max(5, Math.min(49, Number(event.target.value) || 35)),
                    }))
                  }
                />
              </label>

              <label>
                RSI Upper
                <input
                  type="number"
                  min={51}
                  max={95}
                  step={1}
                  value={request.backtest_rsi_upper}
                  onChange={(event) =>
                    setRequest((prev) => ({
                      ...prev,
                      backtest_rsi_upper: Math.max(51, Math.min(95, Number(event.target.value) || 65)),
                    }))
                  }
                />
              </label>

              <label>
                Composite Threshold
                <input
                  type="number"
                  min={0.05}
                  max={0.95}
                  step={0.01}
                  value={request.backtest_composite_threshold}
                  onChange={(event) =>
                    setRequest((prev) => ({
                      ...prev,
                      backtest_composite_threshold: Math.max(
                        0.05,
                        Math.min(0.95, Number(event.target.value) || 0.3),
                      ),
                    }))
                  }
                />
              </label>

              <label>
                Fee (bps)
                <input
                  type="number"
                  min={0}
                  max={100}
                  step={0.1}
                  value={request.backtest_fee_bps}
                  onChange={(event) =>
                    setRequest((prev) => ({
                      ...prev,
                      backtest_fee_bps: Math.max(0, Math.min(100, Number(event.target.value) || 0)),
                    }))
                  }
                />
              </label>

              <label>
                Slippage (bps)
                <input
                  type="number"
                  min={0}
                  max={100}
                  step={0.1}
                  value={request.backtest_slippage_bps}
                  onChange={(event) =>
                    setRequest((prev) => ({
                      ...prev,
                      backtest_slippage_bps: Math.max(0, Math.min(100, Number(event.target.value) || 0)),
                    }))
                  }
                />
              </label>

              <label>
                Horizons (days)
                <input
                  value={backtestHorizonInput}
                  onChange={(event) => setBacktestHorizonInput(event.target.value)}
                  placeholder="1, 5, 10, 20"
                />
              </label>
            </div>
          </div>

          <div className="toggle-row">
            <label>
              <input
                type="checkbox"
                checked={request.include_macro}
                onChange={(event) =>
                  setRequest((prev) => ({ ...prev, include_macro: event.target.checked }))
                }
              />
              Macro (FRED)
            </label>
            <label>
              <input
                type="checkbox"
                checked={request.include_sentiment}
                onChange={(event) =>
                  setRequest((prev) => ({ ...prev, include_sentiment: event.target.checked }))
                }
              />
              Sentiment (Finnhub)
            </label>
            <label>
              <input
                type="checkbox"
                checked={request.include_kalshi}
                onChange={(event) =>
                  setRequest((prev) => ({ ...prev, include_kalshi: event.target.checked }))
                }
              />
              Kalshi Overlay
            </label>
            <label>
              <input
                type="checkbox"
                checked={request.include_backtest}
                onChange={(event) =>
                  setRequest((prev) => ({ ...prev, include_backtest: event.target.checked }))
                }
              />
              Backtesting Lab
            </label>
            <label>
              <input
                type="checkbox"
                checked={liveMode}
                onChange={(event) => setLiveMode(event.target.checked)}
              />
              Live Mode
            </label>
          </div>

          <div className="cta-row">
            <button className="primary-btn" type="submit" disabled={loading}>
              {loading ? "Running Analysis..." : "Run Analysis"}
            </button>
            <span className={`socket-status socket-${socketStatus}`}>Live: {socketStatus}</span>
            <span className="universe-count">Assets: {requestPayload.symbols.length}</span>
          </div>
        </form>
        {error ? <p className="error-text">{error}</p> : null}
      </section>

      <section className="panel chart-panel">
        <h2>Live Volatility Curve</h2>
        <div className="chart-area">
          <ResponsiveContainer width="100%" height={360}>
            <LineChart data={volatilityData}>
              <CartesianGrid strokeDasharray="3 3" stroke="rgba(185, 200, 212, 0.22)" />
              <XAxis dataKey="timestamp_label" stroke="#c8d3dc" minTickGap={24} />
              <YAxis stroke="#c8d3dc" tickFormatter={(value) => `${(numberValue(value) * 100).toFixed(0)}%`} />
              <Tooltip
                contentStyle={{
                  border: "1px solid rgba(223, 238, 248, 0.25)",
                  background: "rgba(13, 28, 38, 0.95)",
                  borderRadius: 10,
                  color: "#e7eef5",
                }}
              />
              <Legend />
              {volatilityKeys.map((symbol, index) => (
                <Line
                  key={symbol}
                  type="monotone"
                  dataKey={symbol}
                  stroke={LINE_COLORS[index % LINE_COLORS.length]}
                  strokeWidth={2}
                  dot={false}
                  connectNulls
                />
              ))}
            </LineChart>
          </ResponsiveContainer>
        </div>
      </section>

      <section className="panel chart-panel">
        <div className="panel-header-row">
          <h2>Technical Indicators</h2>
          <select value={indicatorSymbol} onChange={(event) => setIndicatorSymbol(event.target.value)}>
            {Object.keys(data?.indicators ?? {}).map((symbol) => (
              <option key={symbol} value={symbol}>
                {symbol}
              </option>
            ))}
          </select>
        </div>

        <div className="chart-stack">
          <div className="chart-area compact">
            <ResponsiveContainer width="100%" height={260}>
              <LineChart data={indicatorSeries}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(185, 200, 212, 0.18)" />
                <XAxis dataKey="timestamp_label" stroke="#c8d3dc" minTickGap={24} />
                <YAxis stroke="#c8d3dc" />
                <Tooltip
                  contentStyle={{
                    border: "1px solid rgba(223, 238, 248, 0.25)",
                    background: "rgba(13, 28, 38, 0.95)",
                    borderRadius: 10,
                    color: "#e7eef5",
                  }}
                />
                <Legend />
                <Line type="monotone" dataKey="close" stroke="#f7a630" dot={false} strokeWidth={2} />
                <Line type="monotone" dataKey="sma_20" stroke="#44c2c7" dot={false} />
                <Line type="monotone" dataKey="bb_upper" stroke="#6f8fda" dot={false} strokeDasharray="4 4" />
                <Line type="monotone" dataKey="bb_lower" stroke="#6f8fda" dot={false} strokeDasharray="4 4" />
              </LineChart>
            </ResponsiveContainer>
          </div>

          <div className="chart-area compact">
            <ResponsiveContainer width="100%" height={220}>
              <LineChart data={indicatorSeries}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(185, 200, 212, 0.18)" />
                <XAxis dataKey="timestamp_label" stroke="#c8d3dc" minTickGap={24} />
                <YAxis stroke="#c8d3dc" domain={[0, 100]} />
                <Tooltip
                  contentStyle={{
                    border: "1px solid rgba(223, 238, 248, 0.25)",
                    background: "rgba(13, 28, 38, 0.95)",
                    borderRadius: 10,
                    color: "#e7eef5",
                  }}
                />
                <ReferenceLine y={30} stroke="#db8b2f" strokeDasharray="4 4" />
                <ReferenceLine y={70} stroke="#b5442f" strokeDasharray="4 4" />
                <Line type="monotone" dataKey="rsi_14" stroke="#4ec498" dot={false} strokeWidth={2} />
                <Line type="monotone" dataKey="macd" stroke="#8ea1ff" dot={false} />
                <Line type="monotone" dataKey="macd_signal" stroke="#ffe066" dot={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      </section>

      <section className="panel chart-panel">
        <div className="panel-header-row">
          <h2>Backtesting Lab</h2>
          <div className="backtest-header-badges">
            <span className="socket-status">
              Active Signals: {Math.round(numberValue(backtestSummary.active_signals))}
            </span>
            <span className="socket-status">
              Cost: {numberValue(backtestSummary.total_cost_bps).toFixed(1)} bps
            </span>
          </div>
        </div>

        <p className="panel-subtext">
          Config: RSI {numberValue(data?.backtest.config?.rsi_lower).toFixed(0)} / {numberValue(data?.backtest.config?.rsi_upper).toFixed(0)},
          threshold {numberValue(data?.backtest.config?.composite_threshold).toFixed(2)}, horizons {requestPayload.backtest_horizons.join(", ")}.
        </p>

        <div className="backtest-metrics">
          <div className="stat-card compact">
            <span>Strategy Return (Net)</span>
            <strong>{(numberValue(backtestSummary.strategy_total_return) * 100).toFixed(2)}%</strong>
            <small>CAGR {(numberValue(backtestSummary.strategy_cagr) * 100).toFixed(2)}%</small>
          </div>
          <div className="stat-card compact">
            <span>Strategy Return (Gross)</span>
            <strong>{(numberValue(backtestSummary.strategy_total_return_gross) * 100).toFixed(2)}%</strong>
            <small>CAGR {(numberValue(backtestSummary.strategy_cagr_gross) * 100).toFixed(2)}%</small>
          </div>
          <div className="stat-card compact">
            <span>Buy/Hold Return</span>
            <strong>{(numberValue(backtestSummary.buy_hold_total_return) * 100).toFixed(2)}%</strong>
            <small>CAGR {(numberValue(backtestSummary.buy_hold_cagr) * 100).toFixed(2)}%</small>
          </div>
          <div className="stat-card compact">
            <span>Strategy Sharpe</span>
            <strong>{numberValue(backtestSummary.strategy_sharpe).toFixed(2)}</strong>
            <small>Hit Rate {(numberValue(backtestSummary.hit_rate) * 100).toFixed(1)}%</small>
          </div>
          <div className="stat-card compact">
            <span>Max Drawdown / Cost</span>
            <strong>{(numberValue(backtestSummary.strategy_max_drawdown) * 100).toFixed(2)}%</strong>
            <small>
              Cost Drag {(numberValue(backtestSummary.cost_drag) * 100).toFixed(2)}% | Buy/Hold {(
                numberValue(backtestSummary.buy_hold_max_drawdown) * 100
              ).toFixed(2)}%
            </small>
          </div>
        </div>

        <div className="chart-area">
          <ResponsiveContainer width="100%" height={320}>
            <LineChart data={backtestCurve}>
              <CartesianGrid strokeDasharray="3 3" stroke="rgba(185, 200, 212, 0.22)" />
              <XAxis dataKey="timestamp_label" stroke="#c8d3dc" minTickGap={24} />
              <YAxis stroke="#c8d3dc" domain={["auto", "auto"]} />
              <Tooltip
                contentStyle={{
                  border: "1px solid rgba(223, 238, 248, 0.25)",
                  background: "rgba(13, 28, 38, 0.95)",
                  borderRadius: 10,
                  color: "#e7eef5",
                }}
              />
              <Legend />
              <Line type="monotone" dataKey="strategy" stroke="#66d08f" strokeWidth={2.4} dot={false} />
              <Line
                type="monotone"
                dataKey="strategy_gross"
                stroke="#58a7dc"
                strokeWidth={1.8}
                strokeDasharray="4 4"
                dot={false}
              />
              <Line type="monotone" dataKey="buy_hold" stroke="#f7a630" strokeWidth={2} dot={false} />
            </LineChart>
          </ResponsiveContainer>
        </div>

        <div className="table-shell horizon-table">
          <table>
            <thead>
              <tr>
                <th>Horizon</th>
                <th>Trades</th>
                <th>Edge</th>
                <th>Hit Rate</th>
                <th>Long Avg</th>
                <th>Short Avg</th>
              </tr>
            </thead>
            <tbody>
              {backtestHorizon.map((row, index) => (
                <tr key={`horizon-${index}`}>
                  <td>{numberValue(row.horizon)}d</td>
                  <td>{Math.round(numberValue(row.trade_count))}</td>
                  <td>{(numberValue(row.edge) * 100).toFixed(2)}%</td>
                  <td>{(numberValue(row.hit_rate) * 100).toFixed(1)}%</td>
                  <td>{(numberValue(row.long_avg) * 100).toFixed(2)}%</td>
                  <td>{(numberValue(row.short_avg) * 100).toFixed(2)}%</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <section className="panel split-grid">
        <div>
          <h2>Ricci Curvature Network (3D)</h2>
          <div className="graph-shell" style={{ height: 430 }}>
            <Suspense fallback={<div className="loading-panel">Loading 3D network...</div>}>
              <ForceGraph3D
                graphData={networkGraph}
                width={graphWidth}
                height={430}
                backgroundColor="rgba(0,0,0,0)"
                enableNodeDrag={false}
                cooldownTicks={50}
                nodeColor={(node) => curvatureColor((node as NetworkNode).curvature)}
                nodeVal={(node) => {
                  const volatility = (node as NetworkNode).volatility;
                  return Math.max(2, (volatility + 0.02) * 28);
                }}
                nodeLabel={(node) => {
                  const castNode = node as NetworkNode;
                  return `${castNode.id}<br/>Curvature: ${castNode.curvature.toFixed(4)}<br/>Vol: ${(
                    castNode.volatility * 100
                  ).toFixed(2)}%`;
                }}
                linkColor={(link) => curvatureColor((link as NetworkEdge).curvature)}
                linkWidth={(link) => Math.max(0.8, Math.abs((link as NetworkEdge).correlation) * 2.6)}
              />
            </Suspense>
          </div>
        </div>

        <div>
          <h2>Volatility x Correlation x Curvature</h2>
          <div className="plot-shell">
            <Suspense fallback={<div className="loading-panel">Loading 3D terrain...</div>}>
              <Plot
                data={[
                  {
                    type: "scatter3d",
                    mode: "text+markers",
                    x: (data?.curvature_scatter_3d ?? []).map((point) => point.x),
                    y: (data?.curvature_scatter_3d ?? []).map((point) => point.y),
                    z: (data?.curvature_scatter_3d ?? []).map((point) => point.z),
                    text: (data?.curvature_scatter_3d ?? []).map((point) => point.symbol),
                    textposition: "top center",
                    marker: {
                      size: 6,
                      color: (data?.curvature_scatter_3d ?? []).map((point) => point.z),
                      colorscale: "RdYlGn",
                      opacity: 0.9,
                    },
                  },
                ]}
                layout={{
                  margin: { l: 0, r: 0, b: 0, t: 24 },
                  title: { text: "3D Regime Terrain", font: { color: "#e8f0f5" } },
                  paper_bgcolor: "rgba(0,0,0,0)",
                  scene: {
                    xaxis: { title: "Correlation to Main", color: "#d8e3ec", gridcolor: "#274659" },
                    yaxis: { title: "Annualized Volatility", color: "#d8e3ec", gridcolor: "#274659" },
                    zaxis: { title: "Ricci Curvature", color: "#d8e3ec", gridcolor: "#274659" },
                  },
                  font: {
                    color: "#d8e3ec",
                    family: "IBM Plex Mono, monospace",
                  },
                }}
                config={{ displayModeBar: false, responsive: true }}
                style={{ width: "100%", height: "430px" }}
              />
            </Suspense>
          </div>
        </div>
      </section>

      <section className="panel split-grid">
        <div>
          <h2>ML Connectivity Ranking</h2>
          <div className="table-shell">
            <table>
              <thead>
                <tr>
                  <th>Symbol</th>
                  <th>Theme</th>
                  <th>Score</th>
                  <th>Corr</th>
                  <th>Direction</th>
                </tr>
              </thead>
              <tbody>
                {connectivityRows.map((asset) => (
                  <tr key={`${asset.symbol}-${asset.source}`}>
                    <td>{asset.symbol}</td>
                    <td>{asset.theme}</td>
                    <td>{asset.score.toFixed(3)}</td>
                    <td>{asset.corr.toFixed(3)}</td>
                    <td>{asset.direction}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        <div>
          <h2>Macro + Signals</h2>
          <div className="signal-grid">
            <div className="signal-card">
              <h3>Macro (FRED)</h3>
              {macroLatest.length === 0 ? (
                <p>Macro data unavailable.</p>
              ) : (
                <ul>
                  {macroLatest.slice(0, 6).map(([name, value]) => (
                    <li key={name}>
                      <span>{name}</span>
                      <strong>{value.toFixed(3)}</strong>
                    </li>
                  ))}
                </ul>
              )}
            </div>

            <div className="signal-card">
              <h3>Sentiment (Finnhub)</h3>
              {(data?.sentiment.items ?? []).length === 0 ? (
                <p>{data?.sentiment.message ?? "No sentiment rows."}</p>
              ) : (
                <ul>
                  {(data?.sentiment.items ?? []).slice(0, 5).map((item, index) => (
                    <li key={`${String(item.symbol ?? "asset")}-${index}`}>
                      <span>{String(item.symbol ?? "asset")}</span>
                      <strong>{numberValue(item.company_news_score).toFixed(2)}</strong>
                    </li>
                  ))}
                </ul>
              )}
            </div>

            <div className="signal-card">
              <h3>Kalshi</h3>
              <p className="panel-subtext">
                Focus: {(data?.kalshi.focus_keywords ?? requestPayload.kalshi_keywords).join(", ") || "none"}
              </p>
              {(data?.kalshi.markets ?? []).length === 0 ? <p>{data?.kalshi.message ?? "No Kalshi markets returned."}</p> : null}

              {(data?.kalshi.markets ?? []).length > 0 ? (
                <ul>
                  {(data?.kalshi.markets ?? []).slice(0, 4).map((market) => (
                    <li key={String(market.symbol ?? market.ticker ?? "market")}>
                      <span>{String(market.ticker ?? market.symbol ?? "market")}</span>
                      <strong>{(numberValue(market.yes_probability) * 100).toFixed(1)}%</strong>
                    </li>
                  ))}
                </ul>
              ) : null}

              {(kalshiEvents ?? []).length > 0 ? (
                <ul className="overlay-list">
                  {kalshiEvents.map((event, index) => (
                    <li key={`kalshi-event-${index}`}>
                      <span>{String(event.event_title ?? event.event ?? "event")}</span>
                      <strong>{(numberValue(event.avg_yes_probability) * 100).toFixed(1)}%</strong>
                    </li>
                  ))}
                </ul>
              ) : null}

              {(kalshiThemes ?? []).length > 0 ? (
                <ul className="overlay-list">
                  {kalshiThemes.map((theme, index) => (
                    <li key={`kalshi-theme-${index}`}>
                      <span>{String(theme.theme ?? "theme")}</span>
                      <strong>{numberValue(theme.risk_bias).toFixed(2)}</strong>
                    </li>
                  ))}
                </ul>
              ) : null}
            </div>
          </div>

          <div className="suggestion-list">
            <h3>Optimization Suggestions</h3>
            <ul>
              {(data?.suggestions ?? []).map((suggestion) => (
                <li key={suggestion}>{suggestion}</li>
              ))}
            </ul>
          </div>
        </div>
      </section>
    </div>
  );
}

export default App;
