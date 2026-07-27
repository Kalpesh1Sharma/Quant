"""Run the bounded Phase 3 mean-reversion stop-width hypothesis test.

The fixed grid compares the Phase 1 ``no_stops`` control with the previously
tested tight two-ATR stop and a small set of wider stop/target conditions.
Every run uses the complete Phase 1 walk-forward window set; no strategy is
fitted or trained, and no configurations outside this one-time grid are used.
"""

from __future__ import annotations

import math
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_phase3_stop_evaluation import (
    INITIAL_CAPITAL,
    PERIODS_PER_YEAR,
    RISK_PER_TRADE,
    TEST_PERIOD,
    TRAIN_PERIOD,
    ATR_PERIOD,
    clean_ohlcv,
    fetch_ohlcv,
    generate_windows,
    load_phase1_reference,
    run_strategy_evaluation,
    save_results,
)
from src.backtest.costs import CostModel
from src.strategies.mean_reversion import BollingerRsiMeanReversion


GRID_TICKERS = ("SPY", "AAPL")
BASELINE_COST_SCENARIO = "baseline_10bps"
STRESS_COST_SCENARIO = "stress_25bps"
STOP_GRID: tuple[tuple[str, float | None, float | None], ...] = (
    ("no_stops", None, None),
    ("tight_2atr", 2.0, None),
    ("wide_3atr", 3.0, None),
    ("wide_4atr", 4.0, None),
    ("wide_3atr_target_4atr", 3.0, 4.0),
    ("wide_4atr_target_5atr", 4.0, 5.0),
)


def _profit_factor(value: Any) -> float:
    """Return a sortable profit factor, mapping unavailable values to NaN."""
    try:
        converted = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return converted if math.isfinite(converted) else float("nan")


def _evaluation_lookup(
    evaluations: list[dict[str, Any]], ticker: str
) -> dict[tuple[str, str], dict[str, Any]]:
    """Index one ticker's evaluations by stop configuration and cost scenario."""
    return {
        (evaluation["stop_configuration"], evaluation["cost_scenario"]): evaluation
        for evaluation in evaluations
        if evaluation["ticker"] == ticker
    }


def _baseline_profit_factor(evaluation: dict[str, Any]) -> float:
    """Extract an evaluation's baseline profit factor for sorting and verdicts."""
    return _profit_factor(evaluation["aggregate"]["metrics"]["profit_factor"])


def print_summary(evaluations: list[dict[str, Any]]) -> None:
    """Print baseline-ranked configurations with their stress rows adjacent."""
    if not evaluations:
        print("\nNo successful Phase 3 mean-reversion grid evaluations to report.")
        return

    rows: list[dict[str, Any]] = []
    for ticker in GRID_TICKERS:
        ticker_evaluations = [
            evaluation for evaluation in evaluations if evaluation["ticker"] == ticker
        ]
        baseline_profit_factors = {
            evaluation["stop_configuration"]: _baseline_profit_factor(evaluation)
            for evaluation in ticker_evaluations
            if evaluation["cost_scenario"] == BASELINE_COST_SCENARIO
        }
        for evaluation in ticker_evaluations:
            aggregate = evaluation["aggregate"]
            metrics = aggregate["metrics"]
            rows.append(
                {
                    "ticker": ticker,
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
                    "unrealized_share": aggregate[
                        "unrealized_pnl_share_of_total_gain"
                    ],
                    "_baseline_profit_factor": baseline_profit_factors.get(
                        evaluation["stop_configuration"], float("nan")
                    ),
                    "_cost_order": (
                        0
                        if evaluation["cost_scenario"] == BASELINE_COST_SCENARIO
                        else 1
                    ),
                }
            )

    summary = pd.DataFrame(rows).sort_values(
        by=["ticker", "_baseline_profit_factor", "_cost_order"],
        ascending=[True, False, True],
        na_position="last",
        kind="stable",
    )
    summary = summary.drop(columns=["_baseline_profit_factor", "_cost_order"])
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
        "\nPhase 3 mean-reversion stop-width grid "
        "(each ticker ranked by baseline_10bps profit factor; JSON unrounded):"
    )
    print(summary.to_string(index=False, formatters=formatters))


def _ticker_verdict(
    ticker: str, evaluations: list[dict[str, Any]]
) -> tuple[dict[str, Any], str]:
    """Select a stress-resilient configuration and assess the stop-width claim."""
    lookup = _evaluation_lookup(evaluations, ticker)
    paired_configurations: list[tuple[str, float, float]] = []
    for configuration_name, _, _ in STOP_GRID:
        baseline = lookup.get((configuration_name, BASELINE_COST_SCENARIO))
        stress = lookup.get((configuration_name, STRESS_COST_SCENARIO))
        if baseline is None or stress is None:
            continue
        paired_configurations.append(
            (
                configuration_name,
                _baseline_profit_factor(baseline),
                _baseline_profit_factor(stress),
            )
        )

    eligible = [
        item
        for item in paired_configurations
        if item[1] > 1.0 and item[2] >= 1.0
    ]
    best_eligible = max(eligible, key=lambda item: item[1], default=None)

    no_stops = next(
        (item for item in paired_configurations if item[0] == "no_stops"), None
    )
    tight_stop = next(
        (item for item in paired_configurations if item[0] == "tight_2atr"), None
    )
    wide_configurations = [
        item for item in paired_configurations if item[0].startswith("wide_")
    ]
    best_wide = max(wide_configurations, key=lambda item: item[1], default=None)

    if no_stops is None or tight_stop is None or best_wide is None:
        hypothesis_status = "NOT SUPPORTED (insufficient paired results)"
    elif tight_stop[1] >= no_stops[1]:
        hypothesis_status = (
            "NOT SUPPORTED (the tight 2.0 ATR stop did not reduce the "
            "no_stops baseline profit factor)"
        )
    elif best_wide[1] > tight_stop[1] and (
        best_wide[1] >= no_stops[1]
        or abs(best_wide[1] - no_stops[1])
        < abs(tight_stop[1] - no_stops[1])
    ):
        hypothesis_status = "SUPPORTED"
    elif best_wide[1] > tight_stop[1]:
        hypothesis_status = "PARTIALLY SUPPORTED"
    else:
        hypothesis_status = "NOT SUPPORTED"

    verdict = {
        "ticker": ticker,
        "best_stress_resilient_configuration": (
            None if best_eligible is None else best_eligible[0]
        ),
        "best_stress_resilient_baseline_profit_factor": (
            None if best_eligible is None else best_eligible[1]
        ),
        "best_stress_resilient_stress_profit_factor": (
            None if best_eligible is None else best_eligible[2]
        ),
        "no_stops": no_stops,
        "tight_2atr": tight_stop,
        "best_wide_configuration": best_wide,
        "hypothesis_status": hypothesis_status,
    }

    if best_eligible is None:
        selection_message = (
            f"{ticker}: no configuration both retained a baseline profit factor "
            "above 1 and stayed at or above 1 under stress_25bps."
        )
    else:
        selection_message = (
            f"{ticker}: {best_eligible[0]} had the best eligible baseline "
            f"profit factor ({best_eligible[1]:.4f}) and stress profit factor "
            f"({best_eligible[2]:.4f})."
        )
    return verdict, selection_message


def print_verdict(evaluations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Print ticker-level selections and the bounded wider-stop conclusion."""
    print("\n=== VERDICT: MEAN-REVERSION STOP-WIDTH HYPOTHESIS ===")
    verdicts: list[dict[str, Any]] = []
    statuses: list[str] = []
    for ticker in GRID_TICKERS:
        verdict, selection_message = _ticker_verdict(ticker, evaluations)
        verdicts.append(verdict)
        statuses.append(verdict["hypothesis_status"].split(" ")[0])
        print(selection_message)
        print(
            f"{ticker}: no_stops={verdict['no_stops']}; "
            f"tight_2atr={verdict['tight_2atr']}; "
            f"best_wide={verdict['best_wide_configuration']}."
        )
        print(f"{ticker} hypothesis assessment: {verdict['hypothesis_status']}")

    if statuses and all(status == "SUPPORTED" for status in statuses):
        overall_status = "SUPPORTED"
    elif any(status in {"SUPPORTED", "PARTIALLY"} for status in statuses):
        overall_status = "PARTIALLY SUPPORTED"
    else:
        overall_status = "NOT SUPPORTED"
    print(
        "Overall hypothesis verdict: "
        f"{overall_status}. Wider stops are compared directly with the "
        "no_stops control and tight_2atr reference above."
    )
    return verdicts


def main() -> None:
    """Evaluate the fixed SPY/AAPL mean-reversion stop-width grid once."""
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
        "Phase 3 bounded mean-reversion stop-width grid using the Phase 1 "
        f"date range: {evaluation_start.date().isoformat()} through "
        f"{evaluation_end.date().isoformat()}"
    )
    print(
        "Configurations are fixed: no_stops control, tight_2atr reference, "
        "and the four requested wider-stop conditions only."
    )

    for ticker in GRID_TICKERS:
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
        for (
            stop_configuration,
            stop_loss_atr_multiple,
            take_profit_atr_multiple,
        ) in STOP_GRID:
            for cost_scenario, cost_model in cost_scenarios:
                try:
                    evaluations.append(
                        run_strategy_evaluation(
                            ticker,
                            "mean_reversion",
                            BollingerRsiMeanReversion,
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
                        f"[{ticker}] FAILED mean_reversion / {stop_configuration} / "
                        f"{cost_scenario}: {message}"
                    )
                    failures.append(
                        {
                            "ticker": ticker,
                            "stop_configuration": stop_configuration,
                            "cost_scenario": cost_scenario,
                            "stage": "backtest",
                            "error": message,
                        }
                    )

    print_summary(evaluations)
    verdicts = print_verdict(evaluations)
    payload = {
        "run_timestamp_utc": datetime.now(UTC).isoformat(),
        "phase1_date_range_reference": str(reference_path),
        "requested_start": evaluation_start.isoformat(),
        "requested_end": evaluation_end.isoformat(),
        "evaluation_type": "bounded_phase3_mean_reversion_stop_width_grid",
        "configuration": {
            "tickers": list(GRID_TICKERS),
            "strategy": "bollinger_rsi_mean_reversion",
            "periods_per_year": {
                ticker: PERIODS_PER_YEAR[ticker] for ticker in GRID_TICKERS
            },
            "interval": "1d",
            "initial_capital": INITIAL_CAPITAL,
            "risk_per_trade": RISK_PER_TRADE,
            "atr_period": ATR_PERIOD,
            "train_period": str(TRAIN_PERIOD),
            "test_period": str(TEST_PERIOD),
            "step": str(TEST_PERIOD),
            "stop_grid": [
                {
                    "name": name,
                    "stop_loss_atr_multiple": stop_multiple,
                    "take_profit_atr_multiple": target_multiple,
                }
                for name, stop_multiple, target_multiple in STOP_GRID
            ],
        },
        "methodology_note": (
            "This is a fixed, one-time six-configuration test of whether wider "
            "stops preserve more mean-reversion edge than tight_2atr. no_stops "
            "passes both protective multiples as None and is the Phase 1 control."
        ),
        "verdicts": verdicts,
        "evaluations": evaluations,
        "failures": failures,
    }
    output_path = save_results(
        payload, evaluation_end, filename_prefix="phase3_meanrev_stop_grid"
    )
    print(f"\nSaved complete, unrounded stop-grid data to {output_path}")

    if failures:
        print("\nFailures (other ticker/configuration/cost evaluations continued):")
        for failure in failures:
            context = " / ".join(
                failure[key]
                for key in ("ticker", "stop_configuration", "cost_scenario")
                if key in failure
            )
            print(f"- {context} [{failure['stage']}]: {failure['error']}")
    else:
        print("\nCompleted without fetch or evaluation failures.")


if __name__ == "__main__":
    main()
