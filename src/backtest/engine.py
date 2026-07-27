"""Leakage-safe, bar-by-bar backtesting with next-open execution.

Signals generated from data through row ``t`` are executed only at row
``t + 1``'s open.  In particular, the engine never fills an order at the same
bar's close that produced the signal.  ATR used for sizing at that fill is
also taken from row ``t``, the latest completed bar available at the time.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

import pandas as pd

from src.backtest.costs import CostModel, apply_costs
from src.indicators.atr import atr
from src.position_sizing import fixed_fractional_size
from src.strategies.base import Strategy


@dataclass
class Trade:
    """A filled position, with exit fields unset while the trade is open."""

    entry_date: pd.Timestamp
    exit_date: pd.Timestamp | None
    direction: int
    entry_price: float
    exit_price: float | None
    size: float
    pnl: float | None
    stop_price: float | None = None
    target_price: float | None = None


@dataclass
class BacktestResult:
    """Outputs from one independent backtest simulation.

    ``circuit_breaker_halted`` records whether the circuit breaker blocked
    fresh entries during each bar's next-open execution. Halt and recovery
    transitions are evaluated from that bar's marked close, so they affect
    the following bar's entry decision. Existing-position exits are never
    blocked by the circuit breaker.
    """

    equity_curve: pd.Series
    trades: list[Trade]
    position_history: pd.Series
    circuit_breaker_halted: pd.Series
    circuit_breaker_events: list[dict[str, object]]


_REQUIRED_COLUMNS = ("open", "high", "low", "close", "volume")


def _validate_data(data: pd.DataFrame) -> None:
    """Validate the price data assumptions needed for deterministic fills."""
    missing_columns = [column for column in _REQUIRED_COLUMNS if column not in data]
    if missing_columns:
        raise ValueError(f"data is missing required columns: {missing_columns}")
    if not isinstance(data.index, pd.DatetimeIndex):
        raise TypeError("data must have a DatetimeIndex")
    if not data.index.is_monotonic_increasing or data.index.has_duplicates:
        raise ValueError("data index must be increasing and have no duplicates")
    if data.loc[:, _REQUIRED_COLUMNS].isna().any().any():
        raise ValueError("data contains NaN OHLCV values; fills would be undefined")


def _protective_exit_fill_price(
    position_direction: int,
    stop_price: float | None,
    target_price: float | None,
    bar_open: float,
    bar_high: float,
    bar_low: float,
) -> float | None:
    """Return a raw stop/target fill price for one already-open position.

    A stop-loss takes priority when both the stop and target are reached in a
    single bar, because that bar's intrabar order is unknowable and risk
    control is treated conservatively. A stop crossed by the bar open fills at
    that worse open price; an intrabar stop fills at its configured level.
    Take-profit exits always fill at their configured target, even when the
    bar opens beyond it in the trader's favour, because the target is a limit
    order rather than an opportunity to claim a more favourable gap fill.
    """
    if position_direction not in (-1, 1):
        raise ValueError("position_direction must be -1 or 1")

    if position_direction == 1:
        stop_breached = stop_price is not None and bar_low <= stop_price
        target_breached = target_price is not None and bar_high >= target_price
        if stop_breached:
            return min(stop_price, bar_open)
        if target_breached:
            return target_price
    else:
        stop_breached = stop_price is not None and bar_high >= stop_price
        target_breached = target_price is not None and bar_low <= target_price
        if stop_breached:
            return max(stop_price, bar_open)
        if target_breached:
            return target_price

    return None


def run_backtest(
    data: pd.DataFrame,
    strategy: Strategy,
    initial_capital: float = 100_000.0,
    cost_model: CostModel = CostModel(),
    risk_per_trade: float = 0.01,
    atr_period: int = 14,
    stop_loss_atr_multiple: float | None = 2.0,
    take_profit_atr_multiple: float | None = None,
    max_drawdown_halt: float | None = None,
    max_drawdown_recovery: float | None = None,
) -> BacktestResult:
    """Simulate ``strategy`` one bar at a time using next-bar-open fills.

    A signal at row ``t`` is submitted at row ``t + 1``'s open, never the
    signal bar's close.  Position sizing uses ATR from row ``t`` and equity
    available immediately before the new position is entered.  Existing
    positions are marked to each bar's close.  An open position at the final
    row is intentionally left open (``exit_date`` and ``pnl`` are ``None``)
    rather than being given an unrealistic final close fill.

    ``stop_loss_atr_multiple`` defaults to ``2.0`` because this is the same
    implicit ATR stop distance used by :func:`fixed_fractional_size` when it
    determines position size. Set both protective multiples to ``None`` to
    reproduce the prior signal-only exit behaviour. Protective exits are
    checked before this bar's next-open signal execution. When a bar touches
    both stop and target, the stop wins conservatively; stop gaps fill at the
    worse bar open, while target gaps fill at the configured target limit.

    The optional drawdown circuit breaker blocks only fresh entries after
    marked equity falls below ``peak_equity * (1 - max_drawdown_halt)``. It
    resumes entries once marked equity recovers to at least
    ``peak_equity * (1 - max_drawdown_recovery)``. The thresholds must be
    supplied together, with recovery strictly less than the halt threshold.
    Existing-position exits, including signal, stop-loss, and take-profit
    exits, are never blocked. Signals seen while halted are discarded rather
    than queued, so only the signal active once entries are allowed again can
    open a position.

    Input OHLCV values must be complete and finite.  Invalid data is rejected
    explicitly because a missing price cannot produce an auditable fill.
    """
    _validate_data(data)
    if not isfinite(initial_capital) or initial_capital <= 0:
        raise ValueError("initial_capital must be finite and positive")
    if not isfinite(risk_per_trade) or risk_per_trade < 0:
        raise ValueError("risk_per_trade must be finite and non-negative")
    if atr_period < 1:
        raise ValueError("atr_period must be at least 1")
    for parameter_name, multiple in (
        ("stop_loss_atr_multiple", stop_loss_atr_multiple),
        ("take_profit_atr_multiple", take_profit_atr_multiple),
    ):
        if multiple is not None and (not isfinite(multiple) or multiple <= 0):
            raise ValueError(f"{parameter_name} must be finite and positive or None")
    if (max_drawdown_halt is None) != (max_drawdown_recovery is None):
        raise ValueError(
            "max_drawdown_halt and max_drawdown_recovery must be provided "
            "together or both be None"
        )
    if max_drawdown_halt is not None and max_drawdown_recovery is not None:
        if not isfinite(max_drawdown_halt) or max_drawdown_halt <= 0:
            raise ValueError("max_drawdown_halt must be finite and positive")
        if not isfinite(max_drawdown_recovery) or max_drawdown_recovery < 0:
            raise ValueError("max_drawdown_recovery must be finite and non-negative")
        if max_drawdown_recovery >= max_drawdown_halt:
            raise ValueError(
                "max_drawdown_recovery must be strictly less than "
                "max_drawdown_halt"
            )

    signals = strategy.generate_signals(data)
    if not signals.index.equals(data.index):
        raise ValueError("strategy signals must have exactly data.index")
    if not signals.isin([-1, 0, 1]).all():
        raise ValueError("strategy signals must contain only -1, 0, or 1")

    atr_values = atr(data["high"], data["low"], data["close"], period=atr_period)
    equity_values: list[float] = []
    position_values: list[float] = []
    circuit_breaker_halted_values: list[bool] = []
    trades: list[Trade] = []

    cash = float(initial_capital)
    position_size = 0.0
    position_direction = 0
    entry_price = 0.0
    entry_atr = 0.0
    stop_price: float | None = None
    target_price: float | None = None
    active_trade: Trade | None = None
    protective_exits_enabled = (
        stop_loss_atr_multiple is not None or take_profit_atr_multiple is not None
    )
    circuit_breaker_enabled = max_drawdown_halt is not None
    peak_equity = float(initial_capital)
    circuit_breaker_is_halted = False
    circuit_breaker_events: list[dict[str, object]] = []
    active_circuit_breaker_event: dict[str, object] | None = None

    for row_position, (date, row) in enumerate(data.iterrows()):
        entry_blocked_by_circuit_breaker = (
            circuit_breaker_enabled and circuit_breaker_is_halted
        )
        if row_position > 0:
            if protective_exits_enabled and position_direction != 0:
                raw_protective_exit_price = _protective_exit_fill_price(
                    position_direction=position_direction,
                    stop_price=stop_price,
                    target_price=target_price,
                    bar_open=float(row["open"]),
                    bar_high=float(row["high"]),
                    bar_low=float(row["low"]),
                )
                if raw_protective_exit_price is not None:
                    exit_fill_direction = -position_direction
                    effective_exit_price = apply_costs(
                        raw_protective_exit_price,
                        entry_atr,
                        cost_model,
                        exit_fill_direction,
                    )
                    if position_direction == 1:
                        cash += position_size * effective_exit_price
                    else:
                        cash -= position_size * effective_exit_price

                    pnl = position_direction * (
                        effective_exit_price - entry_price
                    ) * position_size
                    if active_trade is None:
                        raise RuntimeError("open position has no active trade")
                    active_trade.exit_date = date
                    active_trade.exit_price = effective_exit_price
                    active_trade.pnl = pnl
                    active_trade = None
                    position_size = 0.0
                    position_direction = 0
                    stop_price = None
                    target_price = None

            desired_direction = int(signals.iloc[row_position - 1])
            execution_atr = float(atr_values.iloc[row_position - 1])
            open_price = float(row["open"])

            if desired_direction != position_direction:
                if position_direction != 0:
                    exit_fill_direction = -position_direction
                    effective_exit_price = apply_costs(
                        open_price, entry_atr, cost_model, exit_fill_direction
                    )
                    if position_direction == 1:
                        cash += position_size * effective_exit_price
                    else:
                        cash -= position_size * effective_exit_price

                    pnl = position_direction * (
                        effective_exit_price - entry_price
                    ) * position_size
                    if active_trade is None:
                        raise RuntimeError("open position has no active trade")
                    active_trade.exit_date = date
                    active_trade.exit_price = effective_exit_price
                    active_trade.pnl = pnl
                    active_trade = None
                    position_size = 0.0
                    position_direction = 0
                    stop_price = None
                    target_price = None

                # Exits above always run. This gate applies only to the fresh
                # entry that would otherwise follow an exit or flat signal.
                # Blocked signals are intentionally not queued for later bars.
                if desired_direction != 0 and not entry_blocked_by_circuit_breaker:
                    new_size = fixed_fractional_size(
                        equity=cash,
                        risk_per_trade=risk_per_trade,
                        entry_price=open_price,
                        atr_at_entry=execution_atr,
                    )
                    if new_size > 0:
                        effective_entry_price = apply_costs(
                            open_price,
                            execution_atr,
                            cost_model,
                            desired_direction,
                        )
                        if desired_direction == 1:
                            cash -= new_size * effective_entry_price
                        else:
                            cash += new_size * effective_entry_price

                        position_size = new_size
                        position_direction = desired_direction
                        entry_price = effective_entry_price
                        entry_atr = execution_atr
                        if stop_loss_atr_multiple is None:
                            stop_price = None
                        elif desired_direction == 1:
                            stop_price = effective_entry_price - (
                                stop_loss_atr_multiple * execution_atr
                            )
                        else:
                            stop_price = effective_entry_price + (
                                stop_loss_atr_multiple * execution_atr
                            )

                        if take_profit_atr_multiple is None:
                            target_price = None
                        elif desired_direction == 1:
                            target_price = effective_entry_price + (
                                take_profit_atr_multiple * execution_atr
                            )
                        else:
                            target_price = effective_entry_price - (
                                take_profit_atr_multiple * execution_atr
                            )
                        active_trade = Trade(
                            entry_date=date,
                            exit_date=None,
                            direction=desired_direction,
                            entry_price=effective_entry_price,
                            exit_price=None,
                            size=new_size,
                            pnl=None,
                            stop_price=stop_price,
                            target_price=target_price,
                        )
                        trades.append(active_trade)

        close_price = float(row["close"])
        marked_equity = cash + (position_direction * position_size * close_price)
        equity_values.append(marked_equity)
        position_values.append(position_direction * position_size)
        circuit_breaker_halted_values.append(entry_blocked_by_circuit_breaker)

        if circuit_breaker_enabled:
            peak_equity = max(peak_equity, marked_equity)
            if circuit_breaker_is_halted:
                recovery_equity = peak_equity * (1 - max_drawdown_recovery)
                if marked_equity >= recovery_equity:
                    circuit_breaker_is_halted = False
                    if active_circuit_breaker_event is None:
                        raise RuntimeError("halted circuit breaker has no active event")
                    active_circuit_breaker_event["resumed_at_date"] = date
                    active_circuit_breaker_event["resumed_at_equity"] = marked_equity
                    active_circuit_breaker_event = None
            else:
                halt_equity = peak_equity * (1 - max_drawdown_halt)
                if marked_equity < halt_equity:
                    circuit_breaker_is_halted = True
                    active_circuit_breaker_event = {
                        "halted_at_date": date,
                        "halted_at_equity": marked_equity,
                        "peak_equity_at_halt": peak_equity,
                        "resumed_at_date": None,
                        "resumed_at_equity": None,
                    }
                    circuit_breaker_events.append(active_circuit_breaker_event)

    return BacktestResult(
        equity_curve=pd.Series(equity_values, index=data.index, name="equity"),
        trades=trades,
        position_history=pd.Series(
            position_values, index=data.index, name="position", dtype="float64"
        ),
        circuit_breaker_halted=pd.Series(
            circuit_breaker_halted_values,
            index=data.index,
            name="circuit_breaker_halted",
            dtype="bool",
        ),
        circuit_breaker_events=circuit_breaker_events,
    )
