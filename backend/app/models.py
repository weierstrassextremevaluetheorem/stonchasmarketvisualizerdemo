from __future__ import annotations

from pydantic import BaseModel, Field, field_validator, model_validator


ALLOWED_INTERVALS = {"1d", "1h", "60m", "30m", "15m", "5m", "1m"}


class AnalyzeRequest(BaseModel):
    main_symbol: str = Field(default="QQQ", min_length=1, max_length=30)
    symbols: list[str] = Field(
        default_factory=lambda: [
            "QQQ",
            "SPY",
            "AAPL",
            "MSFT",
            "NVDA",
            "AMZN",
            "GOOGL",
            "META",
            "GLD",
            "SLV",
            "UUP",
            "TLT",
            "HYG",
            "DX-Y.NYB",
        ]
    )
    lookback_days: int = Field(default=365, ge=30, le=3650)
    interval: str = Field(default="1d")
    rolling_window: int = Field(default=30, ge=5, le=250)
    correlation_threshold: float = Field(default=0.45, ge=0.05, le=0.99)
    include_macro: bool = True
    include_sentiment: bool = True
    include_kalshi: bool = False
    include_backtest: bool = True
    backtest_rsi_lower: float = Field(default=35.0, ge=5.0, le=49.0)
    backtest_rsi_upper: float = Field(default=65.0, ge=51.0, le=95.0)
    backtest_composite_threshold: float = Field(default=0.3, ge=0.05, le=0.95)
    backtest_fee_bps: float = Field(default=2.0, ge=0.0, le=100.0)
    backtest_slippage_bps: float = Field(default=2.0, ge=0.0, le=100.0)
    backtest_horizons: list[int] = Field(default_factory=lambda: [1, 5, 10, 20])
    kalshi_keywords: list[str] = Field(default_factory=list)
    kalshi_event_limit: int = Field(default=8, ge=2, le=16)
    max_assets: int = Field(default=35, ge=5, le=120)
    refresh_seconds: int = Field(default=30, ge=5, le=300)

    @field_validator("main_symbol")
    @classmethod
    def normalize_main_symbol(cls, value: str) -> str:
        return value.strip().upper()

    @field_validator("symbols", mode="before")
    @classmethod
    def normalize_symbols(cls, value: object) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            tokens = [item.strip().upper() for item in value.split(",") if item.strip()]
            return tokens
        if isinstance(value, list):
            normalized: list[str] = []
            for item in value:
                symbol = str(item).strip().upper()
                if symbol:
                    normalized.append(symbol)
            return normalized
        raise ValueError("symbols must be a list of strings or a comma-separated string")

    @field_validator("interval")
    @classmethod
    def validate_interval(cls, value: str) -> str:
        normalized = value.strip()
        if normalized not in ALLOWED_INTERVALS:
            allowed = ", ".join(sorted(ALLOWED_INTERVALS))
            raise ValueError(f"interval must be one of: {allowed}")
        return normalized

    @field_validator("kalshi_keywords", mode="before")
    @classmethod
    def normalize_kalshi_keywords(cls, value: object) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            tokens = [token.strip().lower() for token in value.split(",") if token.strip()]
            return tokens[:12]
        if isinstance(value, list):
            normalized: list[str] = []
            for item in value:
                token = str(item).strip().lower()
                if token:
                    normalized.append(token)
            return normalized[:12]
        raise ValueError("kalshi_keywords must be a list or comma-separated string")

    @field_validator("backtest_horizons", mode="before")
    @classmethod
    def normalize_backtest_horizons(cls, value: object) -> list[int]:
        if value is None:
            return [1, 5, 10, 20]
        if isinstance(value, str):
            numbers = [token.strip() for token in value.split(",") if token.strip()]
            parsed = []
            for token in numbers:
                try:
                    parsed.append(int(token))
                except ValueError:
                    continue
            return parsed[:8]
        if isinstance(value, list):
            parsed = []
            for item in value:
                try:
                    parsed.append(int(item))
                except (TypeError, ValueError):
                    continue
            return parsed[:8]
        raise ValueError("backtest_horizons must be a list or comma-separated string")

    @field_validator("backtest_horizons")
    @classmethod
    def validate_backtest_horizons(cls, value: list[int]) -> list[int]:
        filtered = sorted({int(horizon) for horizon in value if 1 <= int(horizon) <= 90})
        if not filtered:
            return [1, 5, 10, 20]
        return filtered[:8]

    @model_validator(mode="after")
    def validate_backtest_thresholds(self) -> "AnalyzeRequest":
        if self.backtest_rsi_lower >= self.backtest_rsi_upper:
            raise ValueError("backtest_rsi_lower must be less than backtest_rsi_upper")
        return self
