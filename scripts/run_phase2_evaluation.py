"""Evaluate fixed-split XGBoost signals against matched Phase 1 strategies.

This is a deliberately limited Phase 2 evaluation: a separate XGBoost model
is fit once for each fixed embargoed split, then inferred over that split's
later walk-forward test windows. It is *not* retrained in every walk-forward
window, so its results must not be represented as a fully
walk-forward-retrained ML evaluation.

Like Phase 1, each test window is supplied independently to the backtest
engine.  Indicators therefore warm up from scratch in every window, and
window-ending open positions influence equity metrics without appearing in
completed-trade win-rate or profit-factor metrics.  The reused Phase 1
aggregation records those diagnostics rather than hiding this simplification.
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
from src.data_layer.fetcher import DataQualityReport
from src.strategies.base import Strategy
from src.strategies.mean_reversion import BollingerRsiMeanReversion
from src.strategies.momentum import EmaCrossoverMomentum
from src.strategies.xgboost_signal import (
    XGBoostSignalStrategy,
    train_xgboost_signal,
)


FORWARD_PERIODS = 5
LABEL_THRESHOLD = 0.002
EMBARGO_PERIODS = 5
SPLIT_FRACTIONS = (0.55, 0.65, 0.70)
WEIGHT_CAP_VARIANTS: tuple[tuple[str, float | None], ...] = (
    ("capped_2x", 2.0),
    ("full_balanced", None),
)
StrategyFactory = Callable[[], Strategy]


def select_split_date(data: pd.DataFrame, fraction: float) -> pd.Timestamp:
    """Return a timestamp at ``fraction`` through the cleaned date range."""
    if data.empty or not isinstance(data.index, pd.DatetimeIndex):
        raise ValueError("cleaned data must be non-empty with a DatetimeIndex")
    if not 0 < fraction < 1:
        raise ValueError("split fraction must be strictly between 0 and 1")

    start = data.index.min()
    end = data.index.max()
    split_date = start + ((end - start) * fraction)
    return pd.Timestamp(split_date)


def serialize_quality_report(report: DataQualityReport) -> dict[str, Any]:
    """Keep the fetcher's raw quality findings alongside the evaluation."""
    return {
        "flagged_row_count": report.flagged_row_count,
        "flagged_dates": [date.isoformat() for date in report.flagged_dates],
        "reasons": {
            reason: [date.isoformat() for date in dates]
            for reason, dates in report.reasons.items()
        },
    }


def print_model_quality(
    ticker: str, weight_variant: str, metrics: dict[str, Any]
) -> None:
    """Report held-out classifier quality before any trading evaluation begins."""
    print(
        f"[{ticker} / {weight_variant}] XGBoost model quality: "
        f"train_accuracy={metrics['train_accuracy']:.4f}; "
        f"test_accuracy={metrics['test_accuracy']:.4f}; "
        f"train_rows={metrics['train_row_count']}; test_rows={metrics['test_row_count']}"
    )
    print(f"[{ticker} / {weight_variant}] per-class held-out precision/recall:")
    for signal, values in metrics["test_per_class"].items():
        print(
            f"  signal={signal}: precision={values['precision']:.4f}; "
            f"recall={values['recall']:.4f}; support={values['support']}"
        )

    class_weights = metrics["training_class_weights"]
    print(
        f"[{ticker} / {weight_variant}] training class weights "
        f"(cap={metrics['class_weight_cap']}): "
        + ", ".join(
            f"signal={signal}={weight:.6f}"
            for signal, weight in sorted(
                class_weights.items(), key=lambda item: int(item[0])
            )
        )
    )

    top_features = sorted(
        metrics["feature_importances"].items(),
        key=lambda item: item[1],
        reverse=True,
    )[:5]
    print(
        f"[{ticker} / {weight_variant}] top 5 feature importances: "
        + ", ".join(f"{name}={importance:.6f}" for name, importance in top_features)
    )


def fixed_model_factory(model: XGBoostSignalStrategy) -> StrategyFactory:
    """Return the same trained model for every test window without retraining.

    This is intentionally unlike the rule-based strategy factories:
    ``XGBoostSignalStrategy.generate_signals`` is inference-only and does not
    mutate or fit the model, so reusing the fixed model instance is safe.  A
    fresh model would be untrained and would violate this Phase 2 design.
    """
    return lambda: model


def filter_post_split_windows(
    windows: list[WalkForwardWindow], split_date: pd.Timestamp
) -> list[WalkForwardWindow]:
    """Keep test windows strictly after the fixed-model split and embargo."""
    safe_start = split_date + pd.Timedelta(days=EMBARGO_PERIODS)
    return [window for window in windows if window.test_start >= safe_start]


def run_strategy_evaluation(
    ticker: str,
    strategy_name: str,
    strategy_factory: StrategyFactory,
    cost_scenario: str,
    cost_model: CostModel,
    data: pd.DataFrame,
    windows: list[WalkForwardWindow],
    periods_per_year: int,
    comparison_note: str,
    split_fraction: float,
    weight_variant: str,
) -> dict[str, Any]:
    """Backtest one strategy over the supplied matched OOS windows.

    ``windows`` must already be filtered after the XGBoost split.  This keeps
    the rule-based baselines on precisely the same OOS dates as the fixed
    model, avoiding an apples-to-oranges comparison with their full Phase 1
    evaluation period.
    """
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
    total_gain = float(aggregated.equity_curve.iloc[-1] - aggregated.equity_curve.iloc[0])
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
        "split_fraction": split_fraction,
        "weight_variant": weight_variant,
        "comparison_note": comparison_note,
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
    """Print a combined unambiguous comparison table for all strategies."""
    if not evaluations:
        print("\nNo successful Phase 2 trading evaluations to report.")
        return

    rows: list[dict[str, Any]] = []
    for evaluation in evaluations:
        aggregate = evaluation["aggregate"]
        metrics = aggregate["metrics"]
        rows.append(
            {
                "ticker": evaluation["ticker"],
                "strategy": evaluation["strategy"],
                "split_fraction": evaluation["split_fraction"],
                "weight_variant": evaluation["weight_variant"],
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
                "note": evaluation["comparison_note"],
            }
        )

    summary = pd.DataFrame(rows)
    metric_columns = (
        "open_trades",
        "sharpe",
        "sortino",
        "cagr",
        "max_drawdown",
        "win_rate",
        "profit_factor",
        "unrealized_share",
    )
    formatters = {
        "split_fraction": lambda value: f"{value:.2f}" if pd.notna(value) else "NaN",
        "weight_variant": lambda value: str(value),
    }
    formatters.update(
        {
            column: (
                lambda value, column=column: f"{value:.0f}"
                if column == "open_trades" and pd.notna(value)
                else (f"{value:.4f}" if pd.notna(value) else "NaN")
            )
            for column in metric_columns
        }
    )
    print(
        "\nMatched post-split OOS comparison "
        "(display rounded; JSON unrounded; XGBoost is fixed-split, not retrained):"
    )
    print(summary.to_string(index=False, formatters=formatters))


def main() -> None:
    """Train one fixed model per split fraction and compare matched OOS windows."""
    evaluation_end = pd.Timestamp.now(tz="UTC").normalize()
    evaluation_start = evaluation_end - pd.DateOffset(years=10)
    cost_scenarios: tuple[tuple[str, CostModel], ...] = (
        ("baseline_10bps", CostModel()),
        ("stress_25bps", CostModel(transaction_cost_bps=25.0)),
    )
    evaluations: list[dict[str, Any]] = []
    model_quality: list[dict[str, Any]] = []
    quality_reports: dict[str, dict[str, Any]] = {}
    failures: list[dict[str, Any]] = []

    print(
        "Phase 2 fixed-split XGBoost evaluation: "
        f"{evaluation_start.date().isoformat()} through {evaluation_end.date().isoformat()}"
    )
    print(
        "IMPORTANT: XGBoost is trained once per ticker on a fixed split; it is "
        "not retrained in each walk-forward window. Three split fractions and "
        "two class-weight variants will run per ticker, so the evaluation is "
        "expected to take roughly 6x longer than the original single-split run."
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
            report = fetched.attrs["data_quality_report"]
            if not isinstance(report, DataQualityReport):
                raise ValueError("fetcher returned an unexpected data-quality report")
            quality_reports[ticker] = serialize_quality_report(report)
            cleaned = clean_ohlcv(ticker, fetched)
        except Exception as error:
            message = f"{type(error).__name__}: {error}"
            print(f"[{ticker}] FAILED during fetch/clean: {message}")
            failures.append({"ticker": ticker, "stage": "fetch_clean", "error": message})
            continue

        try:
            all_windows = generate_windows(
                cleaned,
                train_period=TRAIN_PERIOD,
                test_period=TEST_PERIOD,
                step=TEST_PERIOD,
            )
        except Exception as error:
            message = f"{type(error).__name__}: {error}"
            print(f"[{ticker}] FAILED generating walk-forward windows: {message}")
            failures.append({"ticker": ticker, "stage": "window_generation", "error": message})
            continue

        for split_number, split_fraction in enumerate(SPLIT_FRACTIONS, start=1):
            try:
                split_date = select_split_date(cleaned, split_fraction)
            except Exception as error:
                message = f"{type(error).__name__}: {error}"
                print(
                    f"[{ticker}] FAILED selecting split "
                    f"fraction={split_fraction:.2f}: {message}"
                )
                failures.append(
                    {
                        "ticker": ticker,
                        "split_fraction": split_fraction,
                        "stage": "split_selection",
                        "error": message,
                    }
                )
                continue
            filtered_windows = filter_post_split_windows(all_windows, split_date)
            for variant_number, (weight_variant, class_weight_cap) in enumerate(
                WEIGHT_CAP_VARIANTS, start=1
            ):
                print(
                    f"[{ticker}] split {split_number}/{len(SPLIT_FRACTIONS)} "
                    f"(fraction={split_fraction:.2f}), weight variant "
                    f"{variant_number}/{len(WEIGHT_CAP_VARIANTS)} "
                    f"({weight_variant}): training fixed XGBoost model at "
                    f"{split_date.isoformat()} ..."
                )
                try:
                    xgboost_strategy, training_metrics = train_xgboost_signal(
                        cleaned,
                        split_date=split_date,
                        forward_periods=FORWARD_PERIODS,
                        threshold=LABEL_THRESHOLD,
                        embargo_periods=EMBARGO_PERIODS,
                        class_weight_cap=class_weight_cap,
                    )
                    print_model_quality(ticker, weight_variant, training_metrics)
                except Exception as error:
                    message = f"{type(error).__name__}: {error}"
                    print(
                        f"[{ticker}] FAILED XGBoost training for split "
                        f"fraction={split_fraction:.2f}, weight variant "
                        f"{weight_variant}: {message}"
                    )
                    failures.append(
                        {
                            "ticker": ticker,
                            "split_fraction": split_fraction,
                            "weight_variant": weight_variant,
                            "stage": "model_training",
                            "error": message,
                        }
                    )
                    continue

                quality_record = {
                    "ticker": ticker,
                    "split_fraction": split_fraction,
                    "weight_variant": weight_variant,
                    "class_weight_cap": class_weight_cap,
                    "split_date": split_date.isoformat(),
                    "forward_periods": FORWARD_PERIODS,
                    "threshold": LABEL_THRESHOLD,
                    "embargo_periods": EMBARGO_PERIODS,
                    "training_scope": (
                        "single fixed split; model fit only on pre-split, embargoed "
                        "training rows and never retrained per walk-forward window"
                    ),
                    "metrics": training_metrics,
                    "full_window_count": len(all_windows),
                    "filtered_window_count": len(filtered_windows),
                    "filtered_test_start_minimum": (
                        split_date + pd.Timedelta(days=EMBARGO_PERIODS)
                    ).isoformat(),
                }
                model_quality.append(quality_record)
                if not filtered_windows:
                    print(
                        f"[{ticker}] split fraction={split_fraction:.2f}, weight "
                        f"variant={weight_variant} has no post-split walk-forward "
                        "windows; model metrics above are reported, trading "
                        "evaluation skipped."
                    )
                    failures.append(
                        {
                            "ticker": ticker,
                            "split_fraction": split_fraction,
                            "weight_variant": weight_variant,
                            "stage": "trading_evaluation",
                            "error": "no post-split walk-forward test windows",
                        }
                    )
                    continue

                print(
                    f"[{ticker}] split fraction={split_fraction:.2f}, weight "
                    f"variant={weight_variant} uses {len(filtered_windows)} of "
                    f"{len(all_windows)} walk-forward windows."
                )
                strategy_definitions: tuple[tuple[str, StrategyFactory, str], ...] = (
                    (
                        "xgboost",
                        fixed_model_factory(xgboost_strategy),
                        "FIXED-SPLIT MODEL: fewer post-split windows than Phase 1 original table.",
                    ),
                    (
                        "momentum",
                        EmaCrossoverMomentum,
                        "Matched to XGBoost's restricted post-split windows for a fair comparison.",
                    ),
                    (
                        "mean_reversion",
                        BollingerRsiMeanReversion,
                        "Matched to XGBoost's restricted post-split windows for a fair comparison.",
                    ),
                )

                for strategy_name, strategy_factory, comparison_note in strategy_definitions:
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
                                    filtered_windows,
                                    periods_per_year,
                                    comparison_note,
                                    split_fraction,
                                    weight_variant,
                                )
                            )
                        except Exception as error:
                            message = f"{type(error).__name__}: {error}"
                            print(
                                f"[{ticker}] FAILED split fraction={split_fraction:.2f}, "
                                f"weight variant={weight_variant} {strategy_name} / "
                                f"{cost_scenario}: {message}"
                            )
                            failures.append(
                                {
                                    "ticker": ticker,
                                    "split_fraction": split_fraction,
                                    "weight_variant": weight_variant,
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
        "evaluation_type": "fixed_train_test_split_with_post_split_walk_forward_inference",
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
            "split_fractions": list(SPLIT_FRACTIONS),
            "weight_cap_variants": [
                {"name": name, "class_weight_cap": cap}
                for name, cap in WEIGHT_CAP_VARIANTS
            ],
            "forward_periods": FORWARD_PERIODS,
            "label_threshold": LABEL_THRESHOLD,
            "embargo_periods": EMBARGO_PERIODS,
        },
        "known_limitations": [
            "A separate XGBoost model is fitted once for each ticker/split "
            "fraction and is not retrained per walk-forward window. Its "
            "results are not a fully walk-forward-retrained ML evaluation.",
            "All three strategies are restricted to the same filtered "
            "post-split test windows within each split/weight-variant "
            "comparison. These windows are fewer than the original Phase 1 "
            "rule-based table.",
            "Each test window recomputes indicators from a cold start, so its "
            "first ~20-26 rows are flat while indicators warm up.",
            "Equity metrics include marked-to-market open positions at window "
            "ends; win_rate and profit_factor use completed trades only."
        ],
        "data_quality_reports": quality_reports,
        "model_quality": model_quality,
        "evaluations": evaluations,
        "failures": failures,
    }
    output_path = save_results(payload, evaluation_end, "phase2_evaluation")
    print(f"\nSaved complete, unrounded Phase 2 data to {output_path}")

    if failures:
        print("\nFailures (other ticker/strategy evaluations continued):")
        for failure in failures:
            context = " / ".join(
                str(failure[key])
                for key in (
                    "ticker",
                    "split_fraction",
                    "weight_variant",
                    "strategy",
                    "cost_scenario",
                )
                if key in failure
            )
            print(f"- {context} [{failure['stage']}]: {failure['error']}")
    else:
        print("\nCompleted without fetch, training, or evaluation failures.")


if __name__ == "__main__":
    main()
