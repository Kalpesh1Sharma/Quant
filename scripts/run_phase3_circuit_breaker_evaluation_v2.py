"""Evaluate fixed Phase 3 circuit-breaker conditions on two contrasting cases.

The matrix is intentionally bounded: AAPL mean reversion without protective
stops, and SPY momentum with its default two-ATR stop, each tested against two
circuit-breaker settings and the no-breaker control. Every condition uses the
complete Phase 1 walk-forward window set and exact saved Phase 1 date range.
"""

from __future__ import annotations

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

from scripts.run_phase3_stop_evaluation import (
    ATR_PERIOD,
    INITIAL_CAPITAL,
    PERIODS_PER_YEAR,
    RISK_PER_TRADE,
    TEST_PERIOD,
    TRAIN_PERIOD,
    aggregate_walk_forward_results,
    calculate_metrics,
    clean_ohlcv,
    fetch_ohlcv,
    load_phase1_reference,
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
CASES: tuple[tuple[str, str, StrategyFactory, float | None, float | None], ...] = (
    (
        "aapl_mean_reversion_no_stops",
        "AAPL",
        BollingerRsiMeanReversion,
        None,
        None,
    ),
    (
        "spy_momentum_default_stop",
        "SPY",
        EmaCrossoverMomentum,
        2.0,
        None,
    ),
)
CIRCUIT_BREAKER_CONFIGS: tuple[tuple[str, float | None, float | None], ...] = (
    ("no_breaker", None, None),
    ("halt_5_recover_2", 0.05, 0.02),
    ("halt_8_recover_3", 0.08, 0.03),
)
BASELINE_COST_SCENARIO = "baseline_10bps"
STRESS_COST_SCENARIO = "stress_25bps"


def run_circuit_breaker_evaluation(
    case_label: str,
    ticker: str,
    strategy_factory: StrategyFactory,
    stop_loss_atr_multiple: float | None,
    take_profit_atr_multiple: float | None,
    circuit_breaker_configuration: str,
    max_drawdown_halt: float | None,
    max_drawdown_recovery: float | None,
    cost_scenario: str,
    cost_model: CostModel,
    data: pd.DataFrame,
    windows: list[WalkForwardWindow],
    periods_per_year: int,
) -> dict[str, Any]:
    """Run one full-window case/configuration/cost evaluation.

    This is deliberately a minimal wrapper around the project-standard
    walk-forward, aggregation, metric, and serialization helpers. It supplies
    the two circuit-breaker parameters that the earlier stop evaluator does
    not yet expose, and preserves every window's breaker events for audit.
    """
    print(
        f"[{ticker}] running {case_label} / {circuit_breaker_configuration} / "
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
        max_drawdown_halt=max_drawdown_halt,
        max_drawdown_recovery=max_drawdown_recovery,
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
    if len(results) != len(aggregated.window_breakdown):
        raise RuntimeError("walk-forward results and aggregate windows diverged")

    total_halted_bars = 0
    total_events = 0
    windows_with_circuit_breaker: list[dict[str, Any]] = []
    for window_result, window_details in zip(
        results, aggregated.window_breakdown, strict=True
    ):
        halted_bar_count = int(window_result.circuit_breaker_halted.sum())
        events = window_result.circuit_breaker_events
        total_halted_bars += halted_bar_count
        total_events += len(events)
        enriched_window_details = dict(window_details)
        enriched_window_details["circuit_breaker_halted_bar_count"] = halted_bar_count
        enriched_window_details["circuit_breaker_events"] = events
        windows_with_circuit_breaker.append(enriched_window_details)

    return {
        "case": case_label,
        "ticker": ticker,
        "strategy": strategy_factory.__name__,
        "stop_loss_atr_multiple": stop_loss_atr_multiple,
        "take_profit_atr_multiple": take_profit_atr_multiple,
        "circuit_breaker_configuration": circuit_breaker_configuration,
        "max_drawdown_halt": max_drawdown_halt,
        "max_drawdown_recovery": max_drawdown_recovery,
        "cost_scenario": cost_scenario,
        "cost_model": asdict(cost_model),
        "periods_per_year": periods_per_year,
        "window_count": len(windows),
        "zero_trade_window_count": aggregated.zero_trade_windows,
        "circuit_breaker": {
            "event_count": total_events,
            "halted_bar_count": total_halted_bars,
        },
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
        "windows": windows_with_circuit_breaker,
    }


def _metrics(evaluation: dict[str, Any]) -> dict[str, float]:
    """Return the standard unrounded metrics for one successful evaluation."""
    return evaluation["aggregate"]["metrics"]


def _is_finite(value: Any) -> bool:
    """Return whether ``value`` can be treated as a finite comparison value."""
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _baseline_lookup(
    evaluations: list[dict[str, Any]],
) -> dict[tuple[str, str], dict[str, Any]]:
    """Index no-breaker controls by case and cost scenario."""
    return {
        (evaluation["case"], evaluation["cost_scenario"]): evaluation
        for evaluation in evaluations
        if evaluation["circuit_breaker_configuration"] == "no_breaker"
    }


def _drawdown_comparison(
    evaluation: dict[str, Any], baseline: dict[str, Any] | None
) -> tuple[bool | None, float | None, str]:
    """Compare one drawdown with its matching no-breaker control."""
    if evaluation["circuit_breaker_configuration"] == "no_breaker":
        return None, 0.0, "control"
    if baseline is None:
        return None, None, "no_breaker baseline unavailable"

    candidate_drawdown = _metrics(evaluation)["max_drawdown"]
    baseline_drawdown = _metrics(baseline)["max_drawdown"]
    if not (_is_finite(candidate_drawdown) and _is_finite(baseline_drawdown)):
        return None, None, "drawdown comparison unavailable"

    improvement = float(candidate_drawdown) - float(baseline_drawdown)
    if improvement > 0:
        return True, improvement, f"improved by {improvement:.4f}"
    if improvement < 0:
        return False, improvement, f"worsened by {improvement:.4f}"
    return False, 0.0, "unchanged"


def print_summary(evaluations: list[dict[str, Any]]) -> None:
    """Print metrics, breaker diagnostics, and explicit drawdown comparisons."""
    if not evaluations:
        print("\nNo successful circuit-breaker evaluations to report.")
        return

    baseline_by_case_and_cost = _baseline_lookup(evaluations)
    case_order = {case[0]: position for position, case in enumerate(CASES)}
    breaker_order = {
        configuration[0]: position
        for position, configuration in enumerate(CIRCUIT_BREAKER_CONFIGS)
    }
    cost_order = {
        BASELINE_COST_SCENARIO: 0,
        STRESS_COST_SCENARIO: 1,
    }
    rows: list[dict[str, Any]] = []
    for evaluation in evaluations:
        aggregate = evaluation["aggregate"]
        metrics = _metrics(evaluation)
        _, _, drawdown_comparison = _drawdown_comparison(
            evaluation,
            baseline_by_case_and_cost.get(
                (evaluation["case"], evaluation["cost_scenario"])
            ),
        )
        rows.append(
            {
                "case": evaluation["case"],
                "ticker": evaluation["ticker"],
                "breaker": evaluation["circuit_breaker_configuration"],
                "cost": evaluation["cost_scenario"],
                "windows": evaluation["window_count"],
                "trades": aggregate["trade_count"],
                "open_trades": aggregate["open_trade_count"],
                "sharpe": metrics["sharpe_ratio"],
                "sortino": metrics["sortino_ratio"],
                "cagr": metrics["cagr"],
                "max_drawdown": metrics["max_drawdown"],
                "win_rate": metrics["win_rate"],
                "profit_factor": metrics["profit_factor"],
                "breaker_events": evaluation["circuit_breaker"]["event_count"],
                "halted_bars": evaluation["circuit_breaker"]["halted_bar_count"],
                "drawdown_vs_no_breaker": drawdown_comparison,
                "_case_order": case_order[evaluation["case"]],
                "_breaker_order": breaker_order[
                    evaluation["circuit_breaker_configuration"]
                ],
                "_cost_order": cost_order[evaluation["cost_scenario"]],
            }
        )

    summary = pd.DataFrame(rows).sort_values(
        by=["_case_order", "_breaker_order", "_cost_order"],
        kind="stable",
    )
    summary = summary.drop(columns=["_case_order", "_breaker_order", "_cost_order"])
    metric_columns = (
        "sharpe",
        "sortino",
        "cagr",
        "max_drawdown",
        "win_rate",
        "profit_factor",
    )
    formatters = {
        column: (lambda value: f"{value:.4f}" if pd.notna(value) else "NaN")
        for column in metric_columns
    }
    print(
        "\nPhase 3 circuit-breaker comparison "
        "(drawdown_vs_no_breaker is explicit; JSON is unrounded):"
    )
    print(summary.to_string(index=False, formatters=formatters))


def _verdict_for_case_and_cost(
    case_label: str,
    cost_scenario: str,
    evaluations: list[dict[str, Any]],
) -> tuple[dict[str, Any], str]:
    """Select the best drawdown-improving breaker that preserves profit factor."""
    matching = [
        evaluation
        for evaluation in evaluations
        if evaluation["case"] == case_label
        and evaluation["cost_scenario"] == cost_scenario
    ]
    baseline = next(
        (
            evaluation
            for evaluation in matching
            if evaluation["circuit_breaker_configuration"] == "no_breaker"
        ),
        None,
    )
    if baseline is None:
        verdict = {
            "case": case_label,
            "cost_scenario": cost_scenario,
            "selected_configuration": None,
            "reason": "no_breaker baseline unavailable",
        }
        return verdict, f"{case_label} / {cost_scenario}: no_breaker baseline unavailable."

    baseline_metrics = _metrics(baseline)
    baseline_drawdown = baseline_metrics["max_drawdown"]
    baseline_profit_factor = baseline_metrics["profit_factor"]
    if not (_is_finite(baseline_drawdown) and _is_finite(baseline_profit_factor)):
        verdict = {
            "case": case_label,
            "cost_scenario": cost_scenario,
            "selected_configuration": None,
            "reason": "no_breaker comparison metrics are non-finite",
        }
        return (
            verdict,
            f"{case_label} / {cost_scenario}: no eligible configuration; "
            "no_breaker comparison metrics are non-finite.",
        )

    qualifying: list[tuple[dict[str, Any], float]] = []
    for evaluation in matching:
        if evaluation["circuit_breaker_configuration"] == "no_breaker":
            continue
        candidate_metrics = _metrics(evaluation)
        candidate_drawdown = candidate_metrics["max_drawdown"]
        candidate_profit_factor = candidate_metrics["profit_factor"]
        if not (_is_finite(candidate_drawdown) and _is_finite(candidate_profit_factor)):
            continue
        drawdown_improvement = float(candidate_drawdown) - float(baseline_drawdown)
        profit_factor_preserved = float(candidate_profit_factor) >= (
            0.9 * float(baseline_profit_factor)
        )
        if drawdown_improvement > 0 and profit_factor_preserved:
            qualifying.append((evaluation, drawdown_improvement))

    if not qualifying:
        verdict = {
            "case": case_label,
            "cost_scenario": cost_scenario,
            "selected_configuration": None,
            "reason": (
                "no breaker reduced max_drawdown while preserving at least 90% "
                "of no_breaker profit_factor"
            ),
        }
        return (
            verdict,
            f"{case_label} / {cost_scenario}: no circuit-breaker configuration "
            "reduced max_drawdown while retaining at least 90% of the "
            "no_breaker profit factor.",
        )

    best_evaluation, drawdown_improvement = max(
        qualifying,
        key=lambda item: (
            item[1],
            float(_metrics(item[0])["profit_factor"]),
        ),
    )
    selected_metrics = _metrics(best_evaluation)
    verdict = {
        "case": case_label,
        "cost_scenario": cost_scenario,
        "selected_configuration": best_evaluation["circuit_breaker_configuration"],
        "max_drawdown_improvement": drawdown_improvement,
        "baseline_profit_factor": baseline_profit_factor,
        "selected_profit_factor": selected_metrics["profit_factor"],
        "reason": "largest qualifying max_drawdown improvement",
    }
    return (
        verdict,
        f"{case_label} / {cost_scenario}: {best_evaluation['circuit_breaker_configuration']} "
        f"is best; max_drawdown improved by {drawdown_improvement:.4f} while "
        f"profit_factor was {selected_metrics['profit_factor']:.4f} versus "
        f"{baseline_profit_factor:.4f} for no_breaker.",
    )


def print_verdicts(evaluations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Print cost-specific case verdicts against their no-breaker controls."""
    print("\n=== VERDICT: CIRCUIT-BREAKER DRAWDOWN PROTECTION ===")
    verdicts: list[dict[str, Any]] = []
    for case_label, _, _, _, _ in CASES:
        for cost_scenario in (BASELINE_COST_SCENARIO, STRESS_COST_SCENARIO):
            verdict, message = _verdict_for_case_and_cost(
                case_label, cost_scenario, evaluations
            )
            verdicts.append(verdict)
            print(message)
    return verdicts


def main() -> None:
    """Run the complete fixed Phase 3 circuit-breaker comparison matrix."""
    try:
        reference_path, phase1_reference = load_phase1_reference()
    except Exception as error:
        print(
            "FAILED to load the Phase 1 date-range reference: "
            f"{type(error).__name__}: {error}"
        )
        return

    evaluation_start = pd.Timestamp(phase1_reference["requested_start"])
    evaluation_end = pd.Timestamp(phase1_reference["requested_end"])
    cost_scenarios: tuple[tuple[str, CostModel], ...] = (
        (BASELINE_COST_SCENARIO, CostModel()),
        (STRESS_COST_SCENARIO, CostModel(transaction_cost_bps=25.0)),
    )
    evaluations: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []

    print(
        "Phase 3 circuit-breaker evaluation using the exact saved Phase 1 "
        f"date range: {evaluation_start.date().isoformat()} through "
        f"{evaluation_end.date().isoformat()}"
    )
    print(
        "Fixed matrix only: AAPL mean reversion without stops and SPY momentum "
        "with a 2.0 ATR stop, each under no_breaker and two breaker settings."
    )

    for (
        case_label,
        ticker,
        strategy_factory,
        stop_loss_atr_multiple,
        take_profit_atr_multiple,
    ) in CASES:
        periods_per_year = PERIODS_PER_YEAR.get(ticker)
        if periods_per_year is None:
            message = "missing PERIODS_PER_YEAR entry"
            print(f"[{case_label}] FAILED configuration: {message}")
            failures.append({"case": case_label, "stage": "configuration", "error": message})
            continue

        print(f"\n[{case_label}] fetching {ticker} daily OHLCV data ...")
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
            if not windows:
                raise ValueError("no Phase 1 walk-forward windows were generated")
        except Exception as error:
            message = f"{type(error).__name__}: {error}"
            print(f"[{case_label}] FAILED during fetch, clean, or window generation: {message}")
            failures.append({"case": case_label, "stage": "data_setup", "error": message})
            continue

        print(f"[{case_label}] full Phase 1 window set: {len(windows)} windows.")
        for (
            circuit_breaker_configuration,
            max_drawdown_halt,
            max_drawdown_recovery,
        ) in CIRCUIT_BREAKER_CONFIGS:
            for cost_scenario, cost_model in cost_scenarios:
                try:
                    evaluations.append(
                        run_circuit_breaker_evaluation(
                            case_label,
                            ticker,
                            strategy_factory,
                            stop_loss_atr_multiple,
                            take_profit_atr_multiple,
                            circuit_breaker_configuration,
                            max_drawdown_halt,
                            max_drawdown_recovery,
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
                        f"[{case_label}] FAILED {circuit_breaker_configuration} / "
                        f"{cost_scenario}: {message}"
                    )
                    failures.append(
                        {
                            "case": case_label,
                            "ticker": ticker,
                            "circuit_breaker_configuration": circuit_breaker_configuration,
                            "cost_scenario": cost_scenario,
                            "stage": "backtest",
                            "error": message,
                        }
                    )

    print_summary(evaluations)
    verdicts = print_verdicts(evaluations)
    payload = {
        "run_timestamp_utc": datetime.now(UTC).isoformat(),
        "phase1_date_range_reference": str(reference_path),
        "requested_start": evaluation_start.isoformat(),
        "requested_end": evaluation_end.isoformat(),
        "evaluation_type": "bounded_phase3_circuit_breaker_evaluation",
        "configuration": {
            "cases": [
                {
                    "label": label,
                    "ticker": ticker,
                    "strategy": strategy_factory.__name__,
                    "stop_loss_atr_multiple": stop_multiple,
                    "take_profit_atr_multiple": target_multiple,
                }
                for label, ticker, strategy_factory, stop_multiple, target_multiple in CASES
            ],
            "circuit_breaker_configurations": [
                {
                    "name": name,
                    "max_drawdown_halt": halt,
                    "max_drawdown_recovery": recovery,
                }
                for name, halt, recovery in CIRCUIT_BREAKER_CONFIGS
            ],
            "cost_scenarios": [name for name, _ in cost_scenarios],
            "periods_per_year": {
                ticker: PERIODS_PER_YEAR[ticker]
                for _, ticker, _, _, _ in CASES
            },
            "interval": "1d",
            "initial_capital": INITIAL_CAPITAL,
            "risk_per_trade": RISK_PER_TRADE,
            "atr_period": ATR_PERIOD,
            "train_period": str(TRAIN_PERIOD),
            "test_period": str(TEST_PERIOD),
            "step": str(TEST_PERIOD),
            "full_phase1_window_set": True,
        },
        "methodology_note": (
            "The no_breaker control passes both circuit-breaker parameters as "
            "None. Circuit-breaker diagnostics sum independent Phase 1 "
            "walk-forward windows; all per-window events are retained below."
        ),
        "verdicts": verdicts,
        "evaluations": evaluations,
        "failures": failures,
    }
    output_path = save_results(
        payload,
        evaluation_end,
        filename_prefix="phase3_circuit_breaker_evaluation_v2",
    )
    print(f"\nSaved complete, unrounded circuit-breaker data to {output_path}")

    if failures:
        print("\nFailures (other case/configuration/cost evaluations continued):")
        for failure in failures:
            context = " / ".join(
                failure[key]
                for key in (
                    "case",
                    "ticker",
                    "circuit_breaker_configuration",
                    "cost_scenario",
                )
                if key in failure
            )
            print(f"- {context} [{failure['stage']}]: {failure['error']}")
    else:
        print("\nCompleted without fetch or evaluation failures.")


if __name__ == "__main__":
    main()
