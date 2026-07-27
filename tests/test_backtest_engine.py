from __future__ import annotations

from math import nan

import pandas as pd
import pytest

from src.backtest.costs import CostModel
from src.backtest.engine import BacktestResult, run_backtest
from src.position_sizing import fixed_fractional_size
from src.strategies.base import Strategy


def _market_data(opens: list[float], closes: list[float]) -> pd.DataFrame:
    index = pd.date_range("2024-01-01", periods=len(opens), freq="D", tz="UTC")
    return pd.DataFrame(
        {
            "open": opens,
            "high": [open_price + 5.0 for open_price in opens],
            "low": [open_price - 5.0 for open_price in opens],
            "close": closes,
            "volume": 1_000,
        },
        index=index,
    )


def _market_data_with_ohlc(
    opens: list[float],
    highs: list[float],
    lows: list[float],
    closes: list[float],
) -> pd.DataFrame:
    index = pd.date_range("2024-01-01", periods=len(opens), freq="D", tz="UTC")
    return pd.DataFrame(
        {
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": 1_000,
        },
        index=index,
    )


class _SingleTradeStrategy(Strategy):
    """Enter from the first signal and exit from the second signal."""

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        signals = pd.Series(0, index=data.index, dtype="int64")
        signals.iloc[0] = 1
        return signals


class _PersistentLongStrategy(Strategy):
    """Keep submitting a long signal to test post-stop same-bar re-entry."""

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        return pd.Series(1, index=data.index, dtype="int64")


class _ScheduledSignalsStrategy(Strategy):
    """Emit one predetermined signal per data row for circuit-breaker tests."""

    def __init__(self, scheduled_signals: list[int]) -> None:
        self.scheduled_signals = scheduled_signals

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        if len(self.scheduled_signals) != len(data):
            raise ValueError("scheduled signals must match the data length")
        return pd.Series(self.scheduled_signals, index=data.index, dtype="int64")


@pytest.mark.parametrize("invalid_atr", [nan, 0.0, -1.0])
def test_position_sizing_returns_zero_for_invalid_atr(invalid_atr: float) -> None:
    assert fixed_fractional_size(100_000, 0.01, 100.0, invalid_atr) == 0.0


def test_transaction_costs_reduce_final_equity_for_identical_trades() -> None:
    data = _market_data([100.0, 100.0, 120.0], [100.0, 100.0, 120.0])
    strategy = _SingleTradeStrategy()

    cost_free = run_backtest(
        data, strategy, cost_model=CostModel(transaction_cost_bps=0.0), atr_period=1
    )
    with_costs = run_backtest(
        data, strategy, cost_model=CostModel(transaction_cost_bps=10.0), atr_period=1
    )

    assert with_costs.equity_curve.iloc[-1] < cost_free.equity_curve.iloc[-1]


def test_single_long_trade_has_hand_computed_fill_size_and_pnl() -> None:
    data = _market_data([100.0, 100.0, 120.0], [100.0, 100.0, 120.0])

    result = run_backtest(
        data,
        _SingleTradeStrategy(),
        initial_capital=100_000.0,
        cost_model=CostModel(transaction_cost_bps=0.0),
        risk_per_trade=0.01,
        atr_period=1,
    )

    trade = result.trades[0]
    assert trade.entry_price == 100.0
    assert trade.exit_price == 120.0
    assert trade.size == 50.0
    assert trade.pnl == 1_000.0
    assert result.equity_curve.iloc[-1] == 101_000.0


def test_stop_loss_disabled_by_default_reproduces_existing_behavior() -> None:
    data = _market_data([100.0, 100.0, 120.0], [100.0, 100.0, 120.0])

    result = run_backtest(
        data,
        _SingleTradeStrategy(),
        initial_capital=100_000.0,
        cost_model=CostModel(transaction_cost_bps=0.0),
        risk_per_trade=0.01,
        atr_period=1,
        stop_loss_atr_multiple=None,
        take_profit_atr_multiple=None,
    )

    trade = result.trades[0]
    assert trade.entry_price == 100.0
    assert trade.exit_price == 120.0
    assert trade.size == 50.0
    assert trade.pnl == 1_000.0
    assert result.equity_curve.iloc[-1] == 101_000.0


def test_stop_loss_exits_at_stop_price_when_breached_intrabar() -> None:
    data = _market_data_with_ohlc(
        opens=[100.0, 100.0, 100.0],
        highs=[105.0, 105.0, 105.0],
        lows=[95.0, 95.0, 79.0],
        closes=[100.0, 100.0, 90.0],
    )

    result = run_backtest(
        data,
        _SingleTradeStrategy(),
        cost_model=CostModel(transaction_cost_bps=0.0),
        atr_period=1,
    )

    trade = result.trades[0]
    assert trade.stop_price == 80.0
    assert trade.exit_date == data.index[2]
    assert trade.exit_price == 80.0


def test_stop_loss_exits_at_worse_gap_price_when_bar_opens_through_stop() -> None:
    data = _market_data_with_ohlc(
        opens=[100.0, 100.0, 70.0],
        highs=[105.0, 105.0, 75.0],
        lows=[95.0, 95.0, 65.0],
        closes=[100.0, 100.0, 70.0],
    )

    result = run_backtest(
        data,
        _SingleTradeStrategy(),
        cost_model=CostModel(transaction_cost_bps=0.0),
        atr_period=1,
    )

    trade = result.trades[0]
    assert trade.stop_price == 80.0
    assert trade.exit_price == 70.0


def test_take_profit_exits_at_target_price_not_favorable_gap() -> None:
    data = _market_data_with_ohlc(
        opens=[100.0, 100.0, 130.0],
        highs=[105.0, 105.0, 135.0],
        lows=[95.0, 95.0, 125.0],
        closes=[100.0, 100.0, 130.0],
    )

    result = run_backtest(
        data,
        _SingleTradeStrategy(),
        cost_model=CostModel(transaction_cost_bps=0.0),
        atr_period=1,
        stop_loss_atr_multiple=None,
        take_profit_atr_multiple=2.0,
    )

    trade = result.trades[0]
    assert trade.target_price == 120.0
    assert trade.exit_price == 120.0


def test_stop_takes_priority_when_both_stop_and_target_breached_same_bar() -> None:
    data = _market_data_with_ohlc(
        opens=[100.0, 100.0, 100.0],
        highs=[105.0, 105.0, 130.0],
        lows=[95.0, 95.0, 70.0],
        closes=[100.0, 100.0, 100.0],
    )

    result = run_backtest(
        data,
        _SingleTradeStrategy(),
        cost_model=CostModel(transaction_cost_bps=0.0),
        atr_period=1,
        take_profit_atr_multiple=2.0,
    )

    trade = result.trades[0]
    assert trade.stop_price == 80.0
    assert trade.target_price == 120.0
    assert trade.exit_price == 80.0


def test_stop_loss_and_take_profit_fields_are_none_when_disabled() -> None:
    data = _market_data([100.0, 100.0, 120.0], [100.0, 100.0, 120.0])

    result = run_backtest(
        data,
        _SingleTradeStrategy(),
        cost_model=CostModel(transaction_cost_bps=0.0),
        atr_period=1,
        stop_loss_atr_multiple=None,
        take_profit_atr_multiple=None,
    )

    assert result.trades[0].stop_price is None
    assert result.trades[0].target_price is None


def test_new_entry_can_occur_same_bar_after_a_stop_out() -> None:
    data = _market_data_with_ohlc(
        opens=[100.0, 100.0, 100.0, 100.0],
        highs=[105.0, 105.0, 105.0, 105.0],
        lows=[95.0, 95.0, 79.0, 95.0],
        closes=[100.0, 100.0, 90.0, 100.0],
    )

    result = run_backtest(
        data,
        _PersistentLongStrategy(),
        cost_model=CostModel(transaction_cost_bps=0.0),
        atr_period=1,
    )

    stopped_trade, reentered_trade = result.trades
    assert stopped_trade.exit_date == data.index[2]
    assert stopped_trade.exit_price == 80.0
    assert reentered_trade.entry_date == data.index[2]
    assert reentered_trade.exit_date is None


def test_circuit_breaker_disabled_by_default_reproduces_existing_behavior() -> None:
    data = _market_data([100.0, 100.0, 120.0], [100.0, 100.0, 120.0])
    common_arguments = {
        "initial_capital": 100_000.0,
        "cost_model": CostModel(transaction_cost_bps=0.0),
        "risk_per_trade": 0.01,
        "atr_period": 1,
        "stop_loss_atr_multiple": None,
        "take_profit_atr_multiple": None,
    }

    baseline = run_backtest(data, _SingleTradeStrategy(), **common_arguments)
    explicitly_disabled = run_backtest(
        data,
        _SingleTradeStrategy(),
        max_drawdown_halt=None,
        max_drawdown_recovery=None,
        **common_arguments,
    )

    pd.testing.assert_series_equal(
        explicitly_disabled.equity_curve, baseline.equity_curve
    )
    pd.testing.assert_series_equal(
        explicitly_disabled.position_history, baseline.position_history
    )
    assert explicitly_disabled.trades == baseline.trades
    assert explicitly_disabled.trades[0].pnl == 1_000.0
    assert explicitly_disabled.equity_curve.iloc[-1] == 101_000.0
    assert not explicitly_disabled.circuit_breaker_halted.any()
    assert explicitly_disabled.circuit_breaker_events == []


def test_validation_requires_both_halt_and_recovery_together() -> None:
    data = _market_data([100.0, 100.0], [100.0, 100.0])

    with pytest.raises(ValueError, match="provided together"):
        run_backtest(
            data,
            _SingleTradeStrategy(),
            max_drawdown_halt=0.15,
        )
    with pytest.raises(ValueError, match="provided together"):
        run_backtest(
            data,
            _SingleTradeStrategy(),
            max_drawdown_recovery=0.05,
        )


@pytest.mark.parametrize("recovery", [0.15, 0.20])
def test_validation_requires_recovery_strictly_less_than_halt(
    recovery: float,
) -> None:
    data = _market_data([100.0, 100.0], [100.0, 100.0])

    with pytest.raises(ValueError, match="strictly less"):
        run_backtest(
            data,
            _SingleTradeStrategy(),
            max_drawdown_halt=0.15,
            max_drawdown_recovery=recovery,
        )


def test_circuit_breaker_blocks_new_entry_after_drawdown_threshold() -> None:
    data = _market_data(
        [100.0, 100.0, 80.0, 80.0],
        [100.0, 100.0, 80.0, 80.0],
    )
    strategy = _ScheduledSignalsStrategy([1, 0, 1, 0])

    result = run_backtest(
        data,
        strategy,
        cost_model=CostModel(transaction_cost_bps=0.0),
        risk_per_trade=0.10,
        atr_period=1,
        stop_loss_atr_multiple=None,
        take_profit_atr_multiple=None,
        max_drawdown_halt=0.05,
        max_drawdown_recovery=0.02,
    )

    assert len(result.trades) == 1
    assert result.trades[0].exit_date == data.index[2]
    assert result.trades[0].pnl == -10_000.0
    assert result.circuit_breaker_halted.iloc[3]
    assert result.circuit_breaker_events[0]["halted_at_date"] == data.index[2]
    assert result.circuit_breaker_events[0]["resumed_at_date"] is None
    assert result.circuit_breaker_events[0]["resumed_at_equity"] is None


def test_circuit_breaker_does_not_block_exit_of_existing_position() -> None:
    data = _market_data(
        [100.0, 100.0, 80.0, 80.0],
        [100.0, 100.0, 80.0, 80.0],
    )
    strategy = _ScheduledSignalsStrategy([1, 1, 0, 0])

    result = run_backtest(
        data,
        strategy,
        cost_model=CostModel(transaction_cost_bps=0.0),
        risk_per_trade=0.10,
        atr_period=1,
        stop_loss_atr_multiple=None,
        take_profit_atr_multiple=None,
        max_drawdown_halt=0.05,
        max_drawdown_recovery=0.02,
    )

    assert len(result.trades) == 1
    assert result.circuit_breaker_halted.iloc[3]
    assert result.trades[0].exit_date == data.index[3]
    assert result.trades[0].exit_price == 80.0
    assert result.position_history.iloc[3] == 0.0


def _run_recovery_circuit_breaker_fixture() -> tuple[pd.DataFrame, BacktestResult]:
    """Run a drawdown, recovery, and post-recovery entry sequence."""
    data = _market_data(
        [100.0, 100.0, 80.0, 99.0, 99.0, 99.0],
        [100.0, 100.0, 80.0, 99.0, 99.0, 99.0],
    )
    result = run_backtest(
        data,
        _ScheduledSignalsStrategy([1, 1, 1, 0, -1, 0]),
        cost_model=CostModel(transaction_cost_bps=0.0),
        risk_per_trade=0.10,
        atr_period=1,
        stop_loss_atr_multiple=None,
        take_profit_atr_multiple=None,
        max_drawdown_halt=0.05,
        max_drawdown_recovery=0.02,
    )
    return data, result


def test_circuit_breaker_resumes_after_equity_recovery() -> None:
    data, result = _run_recovery_circuit_breaker_fixture()

    assert result.circuit_breaker_halted.iloc[3]
    assert not result.circuit_breaker_halted.iloc[4]
    assert result.trades[0].exit_date == data.index[4]
    assert result.trades[1].direction == -1
    assert result.trades[1].entry_date == data.index[5]


def test_circuit_breaker_events_record_halt_and_resume_correctly() -> None:
    data, result = _run_recovery_circuit_breaker_fixture()

    assert len(result.circuit_breaker_events) == 1
    event = result.circuit_breaker_events[0]
    assert event["halted_at_date"] == data.index[2]
    assert event["halted_at_equity"] == 90_000.0
    assert event["peak_equity_at_halt"] == 100_000.0
    assert event["resumed_at_date"] == data.index[3]
    assert event["resumed_at_equity"] == 99_500.0


def test_signals_during_halt_are_not_queued_for_later_execution() -> None:
    data = _market_data(
        [100.0, 100.0, 80.0, 99.0, 99.0],
        [100.0, 100.0, 80.0, 99.0, 99.0],
    )
    strategy = _ScheduledSignalsStrategy([1, 1, -1, 0, 0])

    result = run_backtest(
        data,
        strategy,
        cost_model=CostModel(transaction_cost_bps=0.0),
        risk_per_trade=0.10,
        atr_period=1,
        stop_loss_atr_multiple=None,
        take_profit_atr_multiple=None,
        max_drawdown_halt=0.05,
        max_drawdown_recovery=0.02,
    )

    assert result.circuit_breaker_halted.iloc[3]
    assert not result.circuit_breaker_halted.iloc[4]
    assert len(result.trades) == 1
    assert result.trades[0].direction == 1
    assert result.trades[0].exit_date == data.index[3]
    assert result.position_history.iloc[4] == 0.0
