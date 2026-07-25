"""Leakage-safe volatility regime classification."""

from __future__ import annotations

import pandas as pd


def compute_volatility_regime(
    data: pd.DataFrame,
    lookback_period: int = 20,
    percentile_window: int = 252,
    high_vol_threshold: float = 0.70,
    low_vol_threshold: float = 0.30,
) -> pd.Series:
    """Return trailing volatility regimes aligned to ``data.index``.

    Realized volatility is the trailing standard deviation of daily returns.
    Its percentile rank is then calculated with ``rolling(...).rank`` over
    only the current and prior ``percentile_window`` volatility values. Thus,
    a regime at row ``t`` cannot be affected by volatility observed after
    row ``t``. Rows without a complete volatility or percentile-rank history
    are classified as ``"neutral"`` rather than left missing.
    """
    if lookback_period < 1:
        raise ValueError("lookback_period must be at least 1")
    if percentile_window < 1:
        raise ValueError("percentile_window must be at least 1")
    if not 0.0 <= low_vol_threshold <= high_vol_threshold <= 1.0:
        raise ValueError(
            "thresholds must satisfy 0 <= low_vol_threshold <= "
            "high_vol_threshold <= 1"
        )
    if "close" not in data.columns:
        raise ValueError("data must contain a close column")

    daily_returns = data["close"].pct_change(fill_method=None)
    realized_volatility = daily_returns.rolling(
        window=lookback_period, min_periods=lookback_period
    ).std()
    trailing_percentile = realized_volatility.rolling(
        window=percentile_window, min_periods=percentile_window
    ).rank(pct=True)

    regimes = pd.Series(
        "neutral", index=data.index, dtype="object", name="volatility_regime"
    )
    regimes.loc[trailing_percentile >= high_vol_threshold] = "high_vol"
    regimes.loc[trailing_percentile <= low_vol_threshold] = "low_vol"
    return regimes
