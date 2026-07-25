"""Compare a volatility-regime switcher on the full Phase 1 window set.

Unlike the fixed-split XGBoost evaluation, this script has no fitted model or
train/test boundary. Every strategy is therefore evaluated on the complete
Phase 1 walk-forward window set, making its momentum and mean-reversion
comparisons methodologically equivalent to the original Phase 1 numbers.
"""

from __future__ import annotations

import sys
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_phase1_evaluation import (
    ATR_PERIOD,
    INITIAL_CAPITAL,
    PERIODS_PER_YEAR,
    RISK_PER_TRADE,
    TEST_PERIOD,
    TICKERS,
    TRAIN_PERIOD,
    aggregate_walk_forward_results,
    calculate_metrics,
    clean_ohlcv,
    fetch_ohlcv,
    save_results,
    series_to_records,
    trade_to_dict,
)
from src.backtest.costs import CostModel
from src.backtest.walk_forward import WalkForwardWindow, generate_windows, run_walk_forward
from src.regime.detector import compute_volatility_regime
from src.strategies.base import Strategy
from src.strategies.mean_reversion import BollingerRsiMeanReversion
from src.strategies.momentum import EmaCrossoverMomentum
from src.strategies.regime_switching import RegimeSwitchingStrategy


REGIME_LABELS = ("high_vol", "low_vol", "neutral")
StrategyFactory = Callable[[], Strategy]


def calculate_regime_distribution(regimes: pd.Series) -> dict[str, Any]:
    """Return unrounded counts and fractions for every regime label."""
    if not regimes.index.is_unique:
        raise ValueError("regime labels must have a unique index")
    if not regimes.isin(REGIME_LABELS).all():
        raise ValueError("regime labels must be high_vol, low_vol, or neutral")

    bar_count = len(regimes)
    counts = {label: int((regimes == label).sum()) for label in REGIME_LABELS}
    fractions = {
        label: (counts[label] / bar_count if bar_count else 0.0)
        for label in REGIME_LABELS
    }
    return {
        "bar_count": bar_count,
        "counts": counts,
        "fractions": fractions,
    }


def print_regime_distribution(ticker: str, distribution: dict[str, Any]) -> None:
    """Print how often the switcher routes to each regime for one ticker."""
    counts = distribution["counts"]
    fractions = distribution["fractions"]
    print(
        f"[{ticker}] full-history regime distribution "
        f"(bars={distribution['bar_count']}): "
        + "; ".join(
            f"{label}={counts[label]} ({fractions[label]:.2%})"
            for label in REGIME_LABELS
        )
    )


def run_strategy_evaluation(
    ticker: str,
    strategy_name: str,
    strategy_factory: StrategyFactory,
    cost_scenario: str,
    cost_model: CostModel,
    data: pd.DataFrame,
    windows: list[WalkForwardWindow],
    periods_per_year: int,
) -> dict[str, Any]:
    """Run one strategy on the complete, unfiltered Phase 1 window set."""
    print(f"[{ticker}] running {strategy_name} / {cost_scenario} ...")
    results = run_walk_forward(
        data,
        strategy_factory,
        windows,
        initial_capital=INITIAL_CAPITAL,
        cost_model=cost_model,
        risk_per_trade=RISK_PER_TRADE,
        atr_period=ATR_PERIOD,
    )
    aggregated = aggregate_walk_forward_results(
        results, windows, INITIAL_CAPITAL, periods_per_year
    )
    metrics = calculate_metrics(
        aggregated.equity_curve, aggregated.trades, periods_per_year
    )
    total_gain = float(
        aggregated.equity_curve.iloc[-1] - aggregated.equity_curve.iloc[0]
    )
    unrealized_share = (
        aggregated.total_unrealized_pnl_estimate / total_gain
        if total_gain != 0
        else float("nan")
    )

    return {
        "ticker": ticker,
        "strategy": strategy_name,
        "cost_scenario": cost_scenario,
        "cost_model": asdict(cost_model),
        "periods_per_year": periods_per_year,
        "window_count": len(windows),
        "zero_trade_window_count": aggregated.zero_trade_windows,
        "aggregate": {
            "equity_start": float(aggregated.equity_curve.iloc[0]),
            "equity_end": float(aggregated.equity_curve.iloc[-1]),
            "trade_count": len(aggregated.trades),
            "completed_trade_count": sum(
                trade.pnl is not None for trade in aggregated.trades
            ),
            "open_trade_count": aggregated.total_open_trade_count,
            "realized_pnl": aggregated.total_realized_pnl,
            "unrealized_pnl_estimate": aggregated.total_unrealized_pnl_estimate,
            "unrealized_pnl_share_of_total_gain": unrealized_share,
            "metrics": metrics,
            "equity_curve": series_to_records(aggregated.equity_curve),
            "trades": [trade_to_dict(trade) for trade in aggregated.trades],
        },
        "windows": aggregated.window_breakdown,
    }


def print_summary(evaluations: list[dict[str, Any]]) -> None:
    """Print Phase 1-comparable metrics plus open-position diagnostics."""
    if not evaluations:
        print("\nNo successful regime-switching evaluations to report.")
        return

    rows: list[dict[str, Any]] = []
    for evaluation in evaluations:
        aggregate = evaluation["aggregate"]
        metrics = aggregate["metrics"]
        rows.append(
            {
                "ticker": evaluation["ticker"],
                "strategy": evaluation["strategy"],
                "cost": evaluation["cost_scenario"],
                "periods_per_year": evaluation["periods_per_year"],
                "windows": evaluation["window_count"],
                "zero_trade_windows": evaluation["zero_trade_window_count"],
                "trades": aggregate["trade_count"],
                "open_trades": aggregate["open_trade_count"],
                "sharpe": metrics["sharpe_ratio"],
                "sortino": metrics["sortino_ratio"],
                "cagr": metrics["cagr"],
                "max_drawdown": metrics["max_drawdown"],
                "win_rate": metrics["win_rate"],
                "profit_factor": metrics["profit_factor"],
                "unrealized_share": aggregate["unrealized_pnl_share_of_total_gain"],
            }
        )

    summary = pd.DataFrame(rows)
    metric_columns = (
        "sharpe",
        "sortino",
        "cagr",
        "max_drawdown",
        "win_rate",
        "profit_factor",
        "unrealized_share",
    )
    formatters = {
        column: (lambda value: f"{value:.4f}" if pd.notna(value) else "NaN")
        for column in metric_columns
    }
    print(
        "\nFull Phase 1-window comparison "
        "(no train/test split restriction; display rounded, JSON unrounded):"
    )
    print(summary.to_string(index=False, formatters=formatters))


def main() -> None:
    """Evaluate all unfitted strategies on the full Phase 1 window set."""
    evaluation_end = pd.Timestamp.now(tz="UTC").normalize()
    evaluation_start = evaluation_end - pd.DateOffset(years=10)
    cost_scenarios: tuple[tuple[str, CostModel], ...] = (
        ("baseline_10bps", CostModel()),
        ("stress_25bps", CostModel(transaction_cost_bps=25.0)),
    )
    evaluations: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    regime_distributions: dict[str, dict[str, Any]] = {}

    print(
        "Regime-switching evaluation: "
        f"{evaluation_start.date().isoformat()} through {evaluation_end.date().isoformat()}"
    )
    print(
        "IMPORTANT: every strategy uses the FULL Phase 1 walk-forward window "
        "set with no train/test split restriction. This is a fair comparison "
        "to Phase 1 because none of these strategies is fitted or trained."
    )

    for ticker in TICKERS:
        periods_per_year = PERIODS_PER_YEAR.get(ticker)
        if periods_per_year is None:
            message = "missing PERIODS_PER_YEAR entry"
            print(f"[{ticker}] FAILED configuration: {message}")
            failures.append({"ticker": ticker, "stage": "configuration", "error": message})
            continue

        print(f"\n[{ticker}] fetching daily OHLCV data ...")
        try:
            fetched = fetch_ohlcv(
                ticker,
                evaluation_start.date().isoformat(),
                evaluation_end.date().isoformat(),
                interval="1d",
            )
            cleaned = clean_ohlcv(ticker, fetched)
        except Exception as error:
            message = f"{type(error).__name__}: {error}"
            print(f"[{ticker}] FAILED during fetch/clean: {message}")
            failures.append({"ticker": ticker, "stage": "fetch_clean", "error": message})
            continue

        try:
            windows = generate_windows(
                cleaned,
                train_period=TRAIN_PERIOD,
                test_period=TEST_PERIOD,
                step=TEST_PERIOD,
            )
        except Exception as error:
            message = f"{type(error).__name__}: {error}"
            print(f"[{ticker}] FAILED generating full Phase 1 windows: {message}")
            failures.append(
                {"ticker": ticker, "stage": "window_generation", "error": message}
            )
            continue

        print(
            f"[{ticker}] full Phase 1 window set: {len(windows)} windows "
            "(unfiltered; no train/test split restriction)."
        )
        try:
            regime_distributions[ticker] = calculate_regime_distribution(
                compute_volatility_regime(cleaned)
            )
            print_regime_distribution(ticker, regime_distributions[ticker])
            window_scale_distribution = calculate_regime_distribution(
                compute_volatility_regime(cleaned, lookback_period=10, percentile_window=60)
            )
            print(
                f"[{ticker}] window-scale (lookback=10, percentile_window=60) "
                f"regime distribution: "
                + "; ".join(
                    f"{label}={window_scale_distribution['counts'][label]} "
                    f"({window_scale_distribution['fractions'][label]:.2%})"
                    for label in REGIME_LABELS
                )
            )
        except Exception as error:
            message = f"{type(error).__name__}: {error}"
            print(f"[{ticker}] FAILED regime-distribution summary: {message}")
            failures.append(
                {
                    "ticker": ticker,
                    "stage": "regime_distribution",
                    "error": message,
                }
            )

        strategy_definitions = (
            ("momentum_only", lambda: EmaCrossoverMomentum()),
            ("mean_reversion_only", lambda: BollingerRsiMeanReversion()),
            (
                "regime_switching",
                # Momentum is intentionally the default in high/neutral regimes;
                # mean reversion is engaged only during detected low volatility.
                lambda: RegimeSwitchingStrategy(
		    high_vol_strategy=EmaCrossoverMomentum(),
		    low_vol_strategy=BollingerRsiMeanReversion(),
		    neutral_strategy=EmaCrossoverMomentum(),
		    lookback_period=10,
		    percentile_window=60,
		),
            ),
        )
        for strategy_name, strategy_factory in strategy_definitions:
            for cost_scenario, cost_model in cost_scenarios:
                try:
                    evaluations.append(
                        run_strategy_evaluation(
                            ticker,
                            strategy_name,
                            strategy_factory,
                            cost_scenario,
                            cost_model,
                            cleaned,
                            windows,
                            periods_per_year,
                        )
                    )
                except Exception as error:
                    message = f"{type(error).__name__}: {error}"
                    print(
                        f"[{ticker}] FAILED {strategy_name} / {cost_scenario}: "
                        f"{message}"
                    )
                    failures.append(
                        {
                            "ticker": ticker,
                            "strategy": strategy_name,
                            "cost_scenario": cost_scenario,
                            "stage": "backtest",
                            "error": message,
                        }
                    )

    print_summary(evaluations)
    payload = {
        "run_timestamp_utc": datetime.now(UTC).isoformat(),
        "requested_start": evaluation_start.isoformat(),
        "requested_end": evaluation_end.isoformat(),
        "evaluation_type": "full_phase1_walk_forward_regime_switching",
        "configuration": {
            "tickers": list(TICKERS),
            "periods_per_year": PERIODS_PER_YEAR,
            "interval": "1d",
            "initial_capital": INITIAL_CAPITAL,
            "risk_per_trade": RISK_PER_TRADE,
            "atr_period": ATR_PERIOD,
            "train_period": str(TRAIN_PERIOD),
            "test_period": str(TEST_PERIOD),
            "step": str(TEST_PERIOD),
            "full_phase1_window_set": True,
            "strategy_design": {
                "high_vol": "ema_crossover_momentum",
                "low_vol": "bollinger_rsi_mean_reversion",
                "neutral": "ema_crossover_momentum",
		"regime_detector_lookback_period": 10,
    		"regime_detector_percentile_window": 60,
    		"parameter_note": (
        		"Deliberately shorter than compute_volatility_regime's defaults "
        		"(lookback_period=20, percentile_window=252). The defaults require "
        		"252 trading days of trailing history, which a single ~126-day "
        		"walk-forward test window can never satisfy -- this caused every "
       			 "row to fall through to the neutral regime, making an earlier run "
       			 "of this evaluation silently identical to momentum_only. Verified "
        		"these shorter values (10, 60) produce a genuine mix of all three "
        		"regimes within a single test window before using them here."
    		),
            },
        },
        "methodology_note": (
            "All strategies use the complete, unfiltered Phase 1 walk-forward "
            "window set. No train/test split restriction is needed because the "
            "strategies are stateless and unfitted."
        ),
        "regime_distributions": regime_distributions,
        "evaluations": evaluations,
        "failures": failures,
    }
    output_path = save_results(
        payload, evaluation_end, filename_prefix="regime_switching_evaluation"
    )
    print(f"\nSaved complete, unrounded regime-switching data to {output_path}")

    if failures:
        print("\nFailures (other ticker/strategy evaluations continued):")
        for failure in failures:
            context = " / ".join(
                failure[key]
                for key in ("ticker", "strategy", "cost_scenario")
                if key in failure
            )
            print(f"- {context} [{failure['stage']}]: {failure['error']}")
    else:
        print("\nCompleted without fetch, regime, or evaluation failures.")


if __name__ == "__main__":
    main()
