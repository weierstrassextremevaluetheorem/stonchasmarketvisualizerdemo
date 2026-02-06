export type Interval = "1d" | "1h" | "60m" | "30m" | "15m" | "5m" | "1m";

export interface AnalyzeRequest {
  main_symbol: string;
  symbols: string[];
  lookback_days: number;
  interval: Interval;
  rolling_window: number;
  correlation_threshold: number;
  include_macro: boolean;
  include_sentiment: boolean;
  include_kalshi: boolean;
  include_backtest: boolean;
  backtest_rsi_lower: number;
  backtest_rsi_upper: number;
  backtest_composite_threshold: number;
  backtest_fee_bps: number;
  backtest_slippage_bps: number;
  backtest_horizons: number[];
  kalshi_keywords: string[];
  kalshi_event_limit: number;
  max_assets: number;
  refresh_seconds: number;
}

export interface AnalysisMeta {
  generated_at: string;
  main_symbol: string;
  input_symbols: string[];
  loaded_symbols: string[];
  data_points: number;
  lookback_days: number;
  interval: string;
  rolling_window: number;
  notes: string[];
  kalshi_focus_keywords?: string[];
  backtest_horizons?: number[];
  live?: boolean;
}

export interface NetworkNode {
  id: string;
  label: string;
  x: number;
  y: number;
  z: number;
  volatility: number;
  curvature: number;
}

export interface NetworkEdge {
  source: string;
  target: string;
  correlation: number;
  curvature: number;
}

export interface RiskSnapshot {
  main_symbol: string;
  latest_volatility: number;
  latest_drawdown: number;
  average_curvature: number;
  negative_curvature_ratio: number;
  market_stress_score: number;
}

export interface ConnectivityAsset {
  symbol: string;
  theme: string;
  score: number;
  corr: number;
  beta: number;
  direction: string;
  source: string;
  title?: string;
}

export interface ConnectivityPayload {
  main_symbol: string;
  model_type: string;
  feature_importance: Record<string, number>;
  ranked_assets: ConnectivityAsset[];
}

export interface AnalysisResponse {
  meta: AnalysisMeta;
  volatility_curve: Array<Record<string, string | number>>;
  indicators: Record<string, Array<Record<string, string | number>>>;
  network_3d: {
    nodes: NetworkNode[];
    edges: NetworkEdge[];
    curvature_source?: string;
  };
  curvature_scatter_3d: Array<{
    symbol: string;
    x: number;
    y: number;
    z: number;
  }>;
  risk_snapshot: RiskSnapshot;
  ml_connectivity: ConnectivityPayload;
  backtest: {
    main_symbol: string;
    config?: Record<string, number | number[]>;
    summary: Record<string, number>;
    horizon_stats: Array<Record<string, number>>;
    equity_curve: Array<Record<string, string | number>>;
  };
  macro: {
    available: boolean;
    series: Array<Record<string, string | number>>;
    latest: Record<string, number>;
  };
  sentiment: {
    available: boolean;
    source: string;
    items: Array<Record<string, unknown>>;
    message?: string;
  };
  kalshi: {
    available: boolean;
    source: string;
    markets: Array<Record<string, unknown>>;
    event_overlay: Array<Record<string, unknown>>;
    theme_overlay: Array<Record<string, unknown>>;
    focus_keywords?: string[];
    message?: string;
  };
  kalshi_overlay: {
    available: boolean;
    top_event?: Record<string, unknown> | null;
    top_theme?: Record<string, unknown> | null;
    risk_bias: number;
    confidence: number;
  };
  suggestions: string[];
}
