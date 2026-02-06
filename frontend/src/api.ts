import type { AnalysisResponse, AnalyzeRequest } from "./types";

const HTTP_BASE = (import.meta.env.VITE_API_BASE_URL as string | undefined) ?? "http://localhost:8000";
const WS_BASE =
  (import.meta.env.VITE_WS_BASE_URL as string | undefined) ??
  HTTP_BASE.replace(/^http:/, "ws:").replace(/^https:/, "wss:");

function sanitizeBase(base: string): string {
  return base.endsWith("/") ? base.slice(0, -1) : base;
}

export async function fetchDefaults(): Promise<Partial<AnalyzeRequest>> {
  const response = await fetch(`${sanitizeBase(HTTP_BASE)}/api/defaults`);
  if (!response.ok) {
    throw new Error(`Failed to load defaults (${response.status})`);
  }
  return (await response.json()) as Partial<AnalyzeRequest>;
}

export async function runAnalysis(request: AnalyzeRequest): Promise<AnalysisResponse> {
  const response = await fetch(`${sanitizeBase(HTTP_BASE)}/api/analyze`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify(request),
  });

  if (!response.ok) {
    let errorMessage = `Request failed (${response.status})`;
    try {
      const payload = (await response.json()) as { detail?: string };
      if (payload.detail) {
        errorMessage = payload.detail;
      }
    } catch {
      // noop
    }
    throw new Error(errorMessage);
  }
  return (await response.json()) as AnalysisResponse;
}

export function buildLiveWebSocketUrl(request: AnalyzeRequest): string {
  const query = new URLSearchParams({
    main_symbol: request.main_symbol,
    symbols: request.symbols.join(","),
    lookback_days: String(request.lookback_days),
    interval: request.interval,
    rolling_window: String(request.rolling_window),
    correlation_threshold: String(request.correlation_threshold),
    include_macro: String(request.include_macro),
    include_sentiment: String(request.include_sentiment),
    include_kalshi: String(request.include_kalshi),
    include_backtest: String(request.include_backtest),
    backtest_rsi_lower: String(request.backtest_rsi_lower),
    backtest_rsi_upper: String(request.backtest_rsi_upper),
    backtest_composite_threshold: String(request.backtest_composite_threshold),
    backtest_fee_bps: String(request.backtest_fee_bps),
    backtest_slippage_bps: String(request.backtest_slippage_bps),
    backtest_horizons: request.backtest_horizons.join(","),
    kalshi_keywords: request.kalshi_keywords.join(","),
    kalshi_event_limit: String(request.kalshi_event_limit),
    max_assets: String(request.max_assets),
    refresh_seconds: String(request.refresh_seconds),
  });
  return `${sanitizeBase(WS_BASE)}/ws/live?${query.toString()}`;
}
