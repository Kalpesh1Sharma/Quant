from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import src.strategies.regime_switching as regime_switching_module
from src.strategies.base import Strategy
from src.strategies.mean_reversion import BollingerRsiMeanReversion
from src.strategies.momentum import EmaCrossoverMomentum
from src.strategies.regime_switching import RegimeSwitchingStrategy


def _market_data(length: int = 160) -> pd.DataFrame:
    index = pd.date_range("2024-01-01", periods=length, freq="D", tz="UTC")
    positions = np.arange(length)
    close = pd.Series(
        100.0 * np.cumprod(1.0 + 0.003 * np.sin(positions * 0.23)), index=index
    )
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


class _ConstantStrategy(Strategy):
    """Test double that records full-frame calls and returns one signal."""

    def __init__(self, signal: int) -> None:
        self.signal = signal
        self.calls: list[pd.Index] = []

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        self.calls.append(data.index)
        return pd.Series(self.signal, index=data.index, dtype="int64", name="signal")


def _switching_strategy() -> RegimeSwitchingStrategy:
    return RegimeSwitchingStrategy(
        high_vol_strategy=EmaCrossoverMomentum(fast_span=3, slow_span=6),
        low_vol_strategy=BollingerRsiMeanReversion(bb_period=5, rsi_period=4),
        neutral_strategy=EmaCrossoverMomentum(fast_span=2, slow_span=5),
        lookback_period=10,
        percentile_window=40,
    )


def test_signals_are_only_negative_one_zero_or_one() -> None:
    signals = _switching_strategy().generate_signals(_market_data())

    assert signals.isin([-1, 0, 1]).all()


def test_switching_selects_the_correct_wrapped_strategy_per_regime(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = _market_data(length=6)
    regimes = pd.Series(
        ["neutral", "high_vol", "low_vol", "high_vol", "neutral", "low_vol"],
        index=data.index,
        name="volatility_regime",
    )
    monkeypatch.setattr(
        regime_switching_module,
        "compute_volatility_regime",
        lambda data, **_: regimes,
    )
    high_vol_strategy = _ConstantStrategy(1)
    low_vol_strategy = _ConstantStrategy(-1)
    neutral_strategy = _ConstantStrategy(0)
    strategy = RegimeSwitchingStrategy(
        high_vol_strategy=high_vol_strategy,
        low_vol_strategy=low_vol_strategy,
        neutral_strategy=neutral_strategy,
        lookback_period=2,
        percentile_window=2,
    )

    signals = strategy.generate_signals(data)

    expected = pd.Series([0, 1, -1, 1, 0, -1], index=data.index, name="signal")
    pd.testing.assert_series_equal(signals, expected)
    for wrapped_strategy in (
        high_vol_strategy,
        low_vol_strategy,
        neutral_strategy,
    ):
        assert wrapped_strategy.calls == [data.index]


def test_signal_index_matches_input_index() -> None:
    data = _market_data()

    signals = _switching_strategy().generate_signals(data)

    assert signals.index.equals(data.index)


def test_signals_are_invariant_to_future_data() -> None:
    data = _market_data()
    strategy = _switching_strategy()

    full_signals = strategy.generate_signals(data)
    prefix_signals = strategy.generate_signals(data.iloc[:120])

    pd.testing.assert_series_equal(full_signals.iloc[:120], prefix_signals)
