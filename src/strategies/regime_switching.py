"""A leakage-safe strategy router driven by trailing volatility regimes."""

from __future__ import annotations

import pandas as pd

from src.regime.detector import compute_volatility_regime
from src.strategies.base import Strategy


class RegimeSwitchingStrategy(Strategy):
    """Route each row to a wrapped strategy using only its current regime."""

    def __init__(
        self,
        high_vol_strategy: Strategy,
        low_vol_strategy: Strategy,
        neutral_strategy: Strategy,
        lookback_period: int = 20,
        percentile_window: int = 252,
        high_vol_threshold: float = 0.70,
        low_vol_threshold: float = 0.30,
    ) -> None:
        """Store the regime-specific strategies and trailing detector settings.

        ``neutral_strategy`` handles both the neutral classification and every
        detector warm-up row, so every input row has an assigned strategy.
        """
        if not isinstance(high_vol_strategy, Strategy):
            raise TypeError("high_vol_strategy must implement Strategy")
        if not isinstance(low_vol_strategy, Strategy):
            raise TypeError("low_vol_strategy must implement Strategy")
        if not isinstance(neutral_strategy, Strategy):
            raise TypeError("neutral_strategy must implement Strategy")
        if lookback_period < 1:
            raise ValueError("lookback_period must be at least 1")
        if percentile_window < 1:
            raise ValueError("percentile_window must be at least 1")
        if not 0.0 <= low_vol_threshold <= high_vol_threshold <= 1.0:
            raise ValueError(
                "thresholds must satisfy 0 <= low_vol_threshold <= "
                "high_vol_threshold <= 1"
            )

        self.high_vol_strategy = high_vol_strategy
        self.low_vol_strategy = low_vol_strategy
        self.neutral_strategy = neutral_strategy
        self.lookback_period = lookback_period
        self.percentile_window = percentile_window
        self.high_vol_threshold = high_vol_threshold
        self.low_vol_threshold = low_vol_threshold

    @staticmethod
    def _validate_wrapped_signals(
        signals: pd.Series, data: pd.DataFrame, strategy_name: str
    ) -> None:
        """Reject wrapped output that violates the strategy interface."""
        if not signals.index.equals(data.index):
            raise ValueError(
                f"{strategy_name} returned signals with an index different from data.index"
            )
        if not signals.isin([-1, 0, 1]).all():
            raise ValueError(f"{strategy_name} returned signals outside -1, 0, 1")

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        """Route full-input wrapped signals without using future observations.

        Regimes use trailing volatility and trailing percentile ranking. Every
        wrapped strategy is evaluated on the complete input frame rather than
        on regime slices, preserving its own indicator warm-up and ensuring a
        signal at row ``t`` uses only data available through row ``t``.
        """
        regimes = compute_volatility_regime(
            data,
            lookback_period=self.lookback_period,
            percentile_window=self.percentile_window,
            high_vol_threshold=self.high_vol_threshold,
            low_vol_threshold=self.low_vol_threshold,
        )
        high_vol_signals = self.high_vol_strategy.generate_signals(data)
        low_vol_signals = self.low_vol_strategy.generate_signals(data)
        neutral_signals = self.neutral_strategy.generate_signals(data)

        self._validate_wrapped_signals(high_vol_signals, data, "high_vol_strategy")
        self._validate_wrapped_signals(low_vol_signals, data, "low_vol_strategy")
        self._validate_wrapped_signals(neutral_signals, data, "neutral_strategy")

        signals = neutral_signals.copy()
        signals.loc[regimes == "high_vol"] = high_vol_signals.loc[
            regimes == "high_vol"
        ]
        signals.loc[regimes == "low_vol"] = low_vol_signals.loc[
            regimes == "low_vol"
        ]
        signals.name = "signal"
        return signals.astype("int64")
