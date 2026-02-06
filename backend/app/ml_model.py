from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

try:
    from sklearn.ensemble import RandomForestClassifier
except Exception:
    RandomForestClassifier = None


ASSET_THEMES = {
    "GLD": "Gold",
    "GC=F": "Gold",
    "SLV": "Silver",
    "SI=F": "Silver",
    "UUP": "US Dollar",
    "DX-Y.NYB": "US Dollar",
    "DXY": "US Dollar",
    "TLT": "Rates",
    "HYG": "Credit",
    "BTC-USD": "Crypto",
    "ETH-USD": "Crypto",
    "QQQ": "Growth Equity",
    "SPY": "Broad Equity",
}

FEATURE_COLUMNS = [
    "abs_corr",
    "beta_abs",
    "rolling_corr_mean_abs",
    "rolling_corr_std",
    "comovement",
    "tail_corr_abs",
    "vol_ratio_fit",
    "lead_corr_abs",
    "lag_corr_abs",
    "macro_corr_1_abs",
    "macro_corr_2_abs",
    "macro_corr_3_abs",
]


def _safe_corr(left: pd.Series, right: pd.Series) -> float:
    aligned = pd.concat([left, right], axis=1).dropna()
    if aligned.shape[0] < 2:
        return 0.0
    value = aligned.iloc[:, 0].corr(aligned.iloc[:, 1])
    if pd.isna(value):
        return 0.0
    return float(value)


def _asset_theme(symbol: str) -> str:
    if symbol.startswith("KALSHI:"):
        return "Prediction Market"
    return ASSET_THEMES.get(symbol, "Equity")


def _heuristic_score(feature_frame: pd.DataFrame) -> pd.Series:
    score = (
        (feature_frame["abs_corr"] * 0.42)
        + (feature_frame["comovement"] * 0.18)
        + (feature_frame["tail_corr_abs"] * 0.14)
        + (feature_frame["rolling_corr_mean_abs"] * 0.14)
        + (feature_frame["vol_ratio_fit"] * 0.12)
    )
    return score.clip(0, 1)


def _label_connected(feature_frame: pd.DataFrame) -> pd.Series:
    connected = (
        (feature_frame["abs_corr"] >= 0.32)
        | (feature_frame["beta_abs"] >= 0.45)
        | (feature_frame["tail_corr_abs"] >= 0.3)
        | (feature_frame["comovement"] >= 0.56)
    )
    return connected.astype(int)


def rank_connected_assets(
    returns: pd.DataFrame,
    main_symbol: str,
    macro_returns: pd.DataFrame | None,
    kalshi_data: dict[str, Any] | None,
) -> dict[str, Any]:
    if main_symbol not in returns.columns:
        return {
            "main_symbol": main_symbol,
            "model_type": "none",
            "feature_importance": {},
            "ranked_assets": [],
        }

    base_returns = returns[main_symbol]
    macro_columns = []
    if macro_returns is not None and not macro_returns.empty:
        macro_columns = list(macro_returns.columns[:3])

    feature_rows: list[dict[str, Any]] = []
    for symbol in returns.columns:
        if symbol == main_symbol:
            continue
        pair = pd.concat([returns[symbol], base_returns], axis=1).dropna()
        if pair.shape[0] < 30:
            continue
        asset_returns = pair.iloc[:, 0]
        main_returns = pair.iloc[:, 1]

        corr = _safe_corr(asset_returns, main_returns)
        covariance = np.cov(asset_returns, main_returns)[0, 1]
        beta = covariance / (main_returns.var() + 1e-9)
        rolling_corr = asset_returns.rolling(20).corr(main_returns).dropna()
        rolling_corr_mean = float(rolling_corr.mean()) if not rolling_corr.empty else 0.0
        rolling_corr_std = float(rolling_corr.std()) if not rolling_corr.empty else 0.0
        comovement = float((np.sign(asset_returns) == np.sign(main_returns)).mean())

        tail_mask = main_returns.abs() >= main_returns.abs().quantile(0.75)
        tail_corr = _safe_corr(asset_returns[tail_mask], main_returns[tail_mask])

        lead_corr = _safe_corr(asset_returns.shift(1), main_returns)
        lag_corr = _safe_corr(asset_returns, main_returns.shift(1))
        vol_ratio = float((asset_returns.std() + 1e-9) / (main_returns.std() + 1e-9))
        vol_ratio_fit = 1.0 / (1.0 + abs(vol_ratio - 1.0))

        macro_values = [0.0, 0.0, 0.0]
        for index, macro_name in enumerate(macro_columns):
            merged = pd.concat([asset_returns, macro_returns[macro_name]], axis=1).dropna()
            if merged.shape[0] < 30:
                continue
            macro_values[index] = _safe_corr(merged.iloc[:, 0], merged.iloc[:, 1])

        feature_rows.append(
            {
                "symbol": symbol,
                "theme": _asset_theme(symbol),
                "corr": corr,
                "beta": float(beta),
                "rolling_corr_mean": rolling_corr_mean,
                "rolling_corr_std": rolling_corr_std,
                "comovement": comovement,
                "tail_corr": tail_corr,
                "lead_corr": lead_corr,
                "lag_corr": lag_corr,
                "vol_ratio": vol_ratio,
                "abs_corr": abs(corr),
                "beta_abs": abs(float(beta)),
                "rolling_corr_mean_abs": abs(rolling_corr_mean),
                "tail_corr_abs": abs(tail_corr),
                "lead_corr_abs": abs(lead_corr),
                "lag_corr_abs": abs(lag_corr),
                "vol_ratio_fit": float(vol_ratio_fit),
                "macro_corr_1_abs": abs(macro_values[0]),
                "macro_corr_2_abs": abs(macro_values[1]),
                "macro_corr_3_abs": abs(macro_values[2]),
            }
        )

    if not feature_rows:
        return {
            "main_symbol": main_symbol,
            "model_type": "none",
            "feature_importance": {},
            "ranked_assets": [],
        }

    feature_frame = pd.DataFrame(feature_rows)
    labels = _label_connected(feature_frame)
    heuristic_scores = _heuristic_score(feature_frame)

    model_type = "heuristic"
    importances: dict[str, float] = {}
    if (
        RandomForestClassifier is not None
        and feature_frame.shape[0] >= 8
        and int(labels.nunique()) > 1
    ):
        model = RandomForestClassifier(
            n_estimators=300,
            random_state=42,
            class_weight="balanced_subsample",
        )
        model.fit(feature_frame[FEATURE_COLUMNS], labels)
        scores = model.predict_proba(feature_frame[FEATURE_COLUMNS])[:, 1]
        feature_frame["connectivity_score"] = np.clip(scores, 0, 1)
        importances = {
            feature: round(float(importance), 6)
            for feature, importance in zip(FEATURE_COLUMNS, model.feature_importances_)
        }
        model_type = "random_forest"
    else:
        feature_frame["connectivity_score"] = heuristic_scores

    feature_frame = feature_frame.sort_values(
        by=["connectivity_score", "abs_corr"], ascending=[False, False]
    )

    ranked_assets: list[dict[str, Any]] = [
        {
            "symbol": main_symbol,
            "theme": _asset_theme(main_symbol),
            "score": 1.0,
            "corr": 1.0,
            "beta": 1.0,
            "direction": "self",
            "source": "anchor",
        }
    ]

    for _, row in feature_frame.iterrows():
        ranked_assets.append(
            {
                "symbol": row["symbol"],
                "theme": row["theme"],
                "score": round(float(row["connectivity_score"]), 6),
                "corr": round(float(row["corr"]), 6),
                "beta": round(float(row["beta"]), 6),
                "direction": "direct" if row["corr"] >= 0 else "inverse",
                "source": model_type,
            }
        )

    kalshi_markets = []
    if isinstance(kalshi_data, dict):
        kalshi_markets = kalshi_data.get("markets", [])

    for market in kalshi_markets[:8]:
        probability = market.get("yes_probability")
        if probability is None:
            continue
        confidence = 1 - abs(float(probability) - 0.5) * 2
        kalshi_score = np.clip((0.45 + (confidence * 0.35)), 0, 1)
        ranked_assets.append(
            {
                "symbol": market.get("symbol", "KALSHI:UNKNOWN"),
                "theme": "Prediction Market",
                "score": round(float(kalshi_score), 6),
                "corr": round(float((0.5 - float(probability)) * 2), 6),
                "beta": 0.0,
                "direction": "context",
                "source": "kalshi_proxy",
                "title": market.get("title"),
            }
        )

    ranked_assets = sorted(ranked_assets, key=lambda item: item["score"], reverse=True)
    return {
        "main_symbol": main_symbol,
        "model_type": model_type,
        "feature_importance": importances,
        "ranked_assets": ranked_assets[:35],
    }
