"""Evaluate Phase 3 protective exits against the exact Phase 1 control.

``no_stops`` passes both protective multiples as ``None`` and must reproduce
the saved Phase 1 results exactly. ``stop_only`` and ``stop_and_target`` are
the new Phase 3 conditions tested against that control. All strategies use
the complete Phase 1 walk-forward window set; none is fitted or trained.
"""

from __future__ import annotations

import json
import math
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
from src.strategies.base import Strategy
from src.strategies.mean_reversion import BollingerRsiMeanReversion
from src.strategies.momentum import EmaCrossoverMomentum


StrategyFactory = Callable[[], Strategy]
MetricComparison = dict[str, dict[str, float]]
SANITY_TICKER = "AAPL"
SANITY_STRATEGY = "mean_reversion"
SANITY_COST_SCENARIO = "baseline_10bps"
METRIC_KEYS = (
    "sharpe_ratio",
    "sortino_ratio",
    "cagr",
    "max_drawdown",
    "win_rate",
    "profit_factor",
)
STOP_CONFIGURATIONS: tuple[tuple[str, float | None, float | None], ...] = (
    ("no_stops", None, None),
    ("stop_only", 2.0, None),
    # A three-ATR target against a two-ATR stop is a 3:2 reward-to-risk ratio.
    ("stop_and_target", 2.0, 3.0),
)


def _latest_phase1_results_path() -> Path:
    """Return the newest saved Phase 1 result used as the control reference."""
    candidates = sorted(Path("results").glob("phase1_evaluation_*.json"))
    if not candidates:
        raise FileNotFoundError(
            "no saved Phase 1 results found; cannot verify the no_stops control"
        )
    return candidates[-1]


def load_phase1_reference() -> tuple[Path, dict[str, Any]]:
    """Load and minimally validate the saved Phase 1 comparison artifact."""
    reference_path = _latest_phase1_results_path()
    with reference_path.open("r", encoding="utf-8") as reference_file:
        payload = json.load(reference_file)

    required_keys = {"requested_start", "requested_end", "evaluations"}
    missing_keys = required_keys - payload.keys()
    if missing_keys:
        raise ValueError(
            f"Phase 1 reference is missing required keys: {sorted(missing_keys)}"
        )
    if not isinstance(payload["evaluations"], list):
        raise ValueError("Phase 1 reference evaluations must be a list")
    return reference_path, payload


def _reference_evaluation(
    reference: dict[str, Any],
    ticker: str,
    strategy_name: str,
    cost_scenario: str,
) -> dict[str, Any]:
    """Find one Phase 1 evaluation by its original strategy identifier."""
    matching = [
        evaluation
        for evaluation in reference["evaluations"]
        if evaluation["ticker"] == ticker
        and evaluation["strategy"] == strategy_name
        and evaluation["cost_scenario"] == cost_scenario
    ]
    if len(matching) != 1:
        raise ValueError(
            "expected exactly one saved Phase 1 evaluation for "
            f"{ticker} / {strategy_name} / {cost_scenario}, found {len(matching)}"
        )
    return matching[0]


def run_strategy_evaluation(
    ticker: str,
    strategy_name: str,
    strategy_factory: StrategyFactory,
    stop_configuration: str,
    stop_loss_atr_multiple: float | None,
    take_profit_atr_multiple: float | None,
    cost_scenario: str,
    cost_model: CostModel,
    data: pd.DataFrame,
    windows: list[WalkForwardWindow],
    periods_per_year: int,
) -> dict[str, Any]:
    """Run one full-window strategy/configuration/cost evaluation.

    Passing both multiples as ``None`` is the no-stops control and invokes
    the engine's pre-Phase-3 signal-only exit behaviour. Other configurations
    exercise its ATR-based stop-loss and take-profit exits.
    """
    print(
        f"[{ticker}] running {strategy_name} / {stop_configuration} / "
        f"{cost_scenario} ..."
    )
    results = run_walk_forward(
        data,
        strategy_factory,
        windows,
        initial_capital=INITIAL_CAPITAL,
        cost_model=cost_model,
        risk_per_trade=RISK_PER_TRADE,
        atr_period=ATR_PERIOD,
        stop_loss_atr_multiple=stop_loss_atr_multiple,
        take_profit_atr_multiple=take_profit_atr_multiple,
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
        "stop_configuration": stop_configuration,
        "stop_loss_atr_multiple": stop_loss_atr_multiple,
        "take_profit_atr_multiple": take_profit_atr_multiple,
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


def compare_control_to_phase1(
    control: dict[str, Any], reference: dict[str, Any]
) -> MetricComparison:
    """Return standard-metric mismatches beyond floating-point precision."""
    mismatches: MetricComparison = {}
    control_metrics = control["aggregate"]["metrics"]
    reference_metrics = reference["aggregate"]["metrics"]
    for metric_name in METRIC_KEYS:
        actual = float(control_metrics[metric_name])
        expected = float(reference_metrics[metric_name])
        if not math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12):
            mismatches[metric_name] = {"expected": expected, "actual": actual}

    for field_name in ("window_count", "zero_trade_window_count"):
        actual_count = int(control[field_name])
        expected_count = int(reference[field_name])
        if actual_count != expected_count:
            mismatches[field_name] = {
                "expected": float(expected_count),
                "actual": float(actual_count),
            }
    return mismatches


def print_sanity_result(
    reference_path: Path,
    control: dict[str, Any],
    mismatches: MetricComparison,
) -> None:
    """Print the mandatory no-stops control result before experiments run."""
    print("\n=== PHASE 3 NO-STOPS SANITY CHECK ===")
    print(
        "Control: AAPL / mean_reversion / no_stops / baseline_10bps. "
        f"Reference: {reference_path}."
    )
    if not mismatches:
        print(
            "PASS: no_stops matches the saved Phase 1 aggregate metrics and "
            "window count within floating-point precision."
        )
        return

    print("FAIL: no_stops differs from the saved Phase 1 control; stopping run.")
    for field_name, values in mismatches.items():
        print(
            f"  {field_name}: expected={values['expected']:.16g}; "
            f"actual={values['actual']:.16g}"
        )
    print(
        "No stop_only or stop_and_target experiments were run because the "
        "control setup is not reproducible."
    )


def print_summary(evaluations: list[dict[str, Any]]) -> None:
    """Print full Phase 1 metrics and open-position diagnostics by condition."""
    if not evaluations:
        print("\nNo successful Phase 3 stop evaluations to report.")
        return

    rows: list[dict[str, Any]] = []
    for evaluation in evaluations:
        aggregate = evaluation["aggregate"]
        metrics = aggregate["metrics"]
        rows.append(
            {
                "ticker": evaluation["ticker"],
                "strategy": evaluation["strategy"],
                "stop_configuration": evaluation["stop_configuration"],
                "cost": evaluation["cost_scenario"],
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
        "\nPhase 3 stop/target comparison "
        "(no_stops is the exact Phase 1 control; JSON is unrounded):"
    )
    print(summary.to_string(index=False, formatters=formatters))


def main() -> None:
    """Verify the Phase 1 control, then evaluate every protective condition."""
    try:
        reference_path, phase1_reference = load_phase1_reference()
    except Exception as error:
        print(f"FAILED to load the required Phase 1 control: {type(error).__name__}: {error}")
        return

    evaluation_start = pd.Timestamp(phase1_reference["requested_start"])
    evaluation_end = pd.Timestamp(phase1_reference["requested_end"])
    cost_scenarios: tuple[tuple[str, CostModel], ...] = (
        ("baseline_10bps", CostModel()),
        ("stress_25bps", CostModel(transaction_cost_bps=25.0)),
    )
    strategy_definitions: tuple[tuple[str, str, StrategyFactory], ...] = (
        ("momentum", "ema_crossover_momentum", EmaCrossoverMomentum),
        (
            "mean_reversion",
            "bollinger_rsi_mean_reversion",
            BollingerRsiMeanReversion,
        ),
    )
    evaluations: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []

    print(
        "Phase 3 stop evaluation using the exact saved Phase 1 date range: "
        f"{evaluation_start.date().isoformat()} through {evaluation_end.date().isoformat()}"
    )
    print(
        "IMPORTANT: no_stops passes both protective multiples as None and is "
        "the Phase 1 control. stop_only and stop_and_target are new Phase 3 "
        "conditions and will run only if that control passes."
    )

    sanity_strategy_factory = BollingerRsiMeanReversion
    print(f"\n[{SANITY_TICKER}] fetching data for mandatory no_stops sanity check ...")
    try:
        sanity_fetched = fetch_ohlcv(
            SANITY_TICKER,
            evaluation_start.date().isoformat(),
            evaluation_end.date().isoformat(),
            interval="1d",
        )
        sanity_data = clean_ohlcv(SANITY_TICKER, sanity_fetched)

        reference_last_date = pd.Timestamp(
            phase1_reference["evaluations"][0]["aggregate"]["equity_curve"][-1]["date"]
        )
        sanity_data = sanity_data.loc[sanity_data.index <= reference_last_date]
        sanity_windows = generate_windows(
            sanity_data,
            train_period=TRAIN_PERIOD,
            test_period=TEST_PERIOD,
            step=TEST_PERIOD,
        )
        sanity_control = run_strategy_evaluation(
            SANITY_TICKER,
            SANITY_STRATEGY,
            sanity_strategy_factory,
            "no_stops",
            None,
            None,
            SANITY_COST_SCENARIO,
            CostModel(),
            sanity_data,
            sanity_windows,
            PERIODS_PER_YEAR[SANITY_TICKER],
        )
        sanity_reference = _reference_evaluation(
            phase1_reference,
            SANITY_TICKER,
            "bollinger_rsi_mean_reversion",
            SANITY_COST_SCENARIO,
        )
        sanity_mismatches = compare_control_to_phase1(
            sanity_control, sanity_reference
        )
    except Exception as error:
        print("\n=== PHASE 3 NO-STOPS SANITY CHECK ===")
        print(
            "FAIL: could not execute the required control; stopping run: "
            f"{type(error).__name__}: {error}"
        )
        return

    print_sanity_result(reference_path, sanity_control, sanity_mismatches)
    if sanity_mismatches:
        return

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
            windows = generate_windows(
                cleaned,
                train_period=TRAIN_PERIOD,
                test_period=TEST_PERIOD,
                step=TEST_PERIOD,
            )
        except Exception as error:
            message = f"{type(error).__name__}: {error}"
            print(f"[{ticker}] FAILED during fetch, clean, or window generation: {message}")
            failures.append({"ticker": ticker, "stage": "data_setup", "error": message})
            continue

        print(f"[{ticker}] full Phase 1 window set: {len(windows)} windows.")
        for strategy_name, _, strategy_factory in strategy_definitions:
            for (
                stop_configuration,
                stop_loss_atr_multiple,
                take_profit_atr_multiple,
            ) in STOP_CONFIGURATIONS:
                for cost_scenario, cost_model in cost_scenarios:
                    try:
                        evaluations.append(
                            run_strategy_evaluation(
                                ticker,
                                strategy_name,
                                strategy_factory,
                                stop_configuration,
                                stop_loss_atr_multiple,
                                take_profit_atr_multiple,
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
                            f"[{ticker}] FAILED {strategy_name} / "
                            f"{stop_configuration} / {cost_scenario}: {message}"
                        )
                        failures.append(
                            {
                                "ticker": ticker,
                                "strategy": strategy_name,
                                "stop_configuration": stop_configuration,
                                "cost_scenario": cost_scenario,
                                "stage": "backtest",
                                "error": message,
                            }
                        )

    print_summary(evaluations)
    payload = {
        "run_timestamp_utc": datetime.now(UTC).isoformat(),
        "phase1_control_reference": str(reference_path),
        "requested_start": evaluation_start.isoformat(),
        "requested_end": evaluation_end.isoformat(),
        "evaluation_type": "full_phase1_walk_forward_phase3_protective_exits",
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
            "stop_configurations": [
                {
                    "name": name,
                    "stop_loss_atr_multiple": stop_multiple,
                    "take_profit_atr_multiple": target_multiple,
                }
                for name, stop_multiple, target_multiple in STOP_CONFIGURATIONS
            ],
        },
        "sanity_check": {
            "ticker": SANITY_TICKER,
            "strategy": SANITY_STRATEGY,
            "cost_scenario": SANITY_COST_SCENARIO,
            "passed": True,
            "mismatches": sanity_mismatches,
        },
        "methodology_note": (
            "no_stops is the Phase 1 control and passes both protective "
            "multiples as None. stop_only and stop_and_target use the same "
            "complete, unfiltered Phase 1 walk-forward windows."
        ),
        "evaluations": evaluations,
        "failures": failures,
    }
    output_path = save_results(
        payload, evaluation_end, filename_prefix="phase3_stop_evaluation"
    )
    print(f"\nSaved complete, unrounded Phase 3 stop data to {output_path}")

    if failures:
        print("\nFailures (other ticker/strategy/configuration evaluations continued):")
        for failure in failures:
            context = " / ".join(
                failure[key]
                for key in (
                    "ticker",
                    "strategy",
                    "stop_configuration",
                    "cost_scenario",
                )
                if key in failure
            )
            print(f"- {context} [{failure['stage']}]: {failure['error']}")
    else:
        print("\nCompleted without fetch, sanity, or evaluation failures.")


if __name__ == "__main__":
    main()
