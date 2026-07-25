from __future__ import annotations

import numpy as np
import pandas as pd

from src.regime.detector import compute_volatility_regime


def _market_data_from_returns(returns: np.ndarray) -> pd.DataFrame:
    """Build an OHLCV frame from a deterministic sequence of daily returns."""
    index = pd.date_range("2024-01-01", periods=len(returns), freq="D", tz="UTC")
    close = pd.Series(100.0 * np.cumprod(1.0 + returns), index=index)
    return pd.DataFrame(
        {
            "open": close,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": 1_000.0,
        },
        index=index,
    )


def _varying_market_data(length: int = 240) -> pd.DataFrame:
    positions = np.arange(length)
    returns = 0.002 * np.sin(positions * 0.19) + 0.001 * np.cos(positions * 0.07)
    return _market_data_from_returns(returns)


def test_regime_percentile_is_trailing_only_not_leaked() -> None:
    data = _varying_market_data()

    full_regimes = compute_volatility_regime(
        data, lookback_period=10, percentile_window=40
    )
    prefix_regimes = compute_volatility_regime(
        data.iloc[:180], lookback_period=10, percentile_window=40
    )

    pd.testing.assert_series_equal(full_regimes.iloc[:180], prefix_regimes)


def test_regime_labels_are_one_of_three_valid_values() -> None:
    regimes = compute_volatility_regime(
        _varying_market_data(), lookback_period=10, percentile_window=40
    )

    assert regimes.notna().all()
    assert regimes.isin({"high_vol", "low_vol", "neutral"}).all()


def test_regime_classifies_a_known_volatility_spike_as_high_vol() -> None:
    low_vol_returns = np.resize(np.array([0.0001, -0.0001]), 140)
    high_vol_returns = np.resize(np.array([0.04, -0.04]), 100)
    spike_start = len(low_vol_returns)
    data = _market_data_from_returns(np.concatenate([low_vol_returns, high_vol_returns]))

    regimes = compute_volatility_regime(
        data, lookback_period=10, percentile_window=40
    )

    expected_detection_window = regimes.iloc[spike_start + 9 : spike_start + 35]
    assert (expected_detection_window == "high_vol").any()


def test_insufficient_history_returns_neutral_not_nan_or_error() -> None:
    lookback_period = 10
    percentile_window = 40
    regimes = compute_volatility_regime(
        _varying_market_data(),
        lookback_period=lookback_period,
        percentile_window=percentile_window,
    )

    first_possible_percentile_position = lookback_period + percentile_window - 1
    assert regimes.iloc[:first_possible_percentile_position].eq("neutral").all()
    assert regimes.notna().all()
