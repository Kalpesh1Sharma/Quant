# Phase 2 — ML Signal Evaluation: Findings

**Status: negative result, reported in full.** This document exists because a
rigorous negative finding is real research output, not a failure to hide. It
also leaves a clear record for revisiting this work later without repeating
the same investigation from scratch.

## What was built

- **Leakage-safe feature engineering** (`src/features/engineering.py`):
  trailing-only technical/statistical features (returns, indicator values,
  rolling volatility, volume z-score, lagged returns), verified via the same
  truncation-invariance test pattern used for Phase 1 strategies.
- **Forward-looking label construction** (`build_labels`) with an explicit,
  loudly-documented leakage warning, since labels are the one place in this
  codebase where looking forward is intentional.
- **A train/test splitting utility with embargo protection**
  (`train_test_split_by_date`) that excludes rows near the split boundary
  whose forward-looking labels could otherwise depend on test-side prices —
  and validates `embargo_periods >= forward_periods` explicitly, after a
  review caught that the two parameters had no enforced relationship and
  could silently leak if mismatched.
- **An XGBoost-based `Strategy` implementation** (`xgboost_signal.py`) that
  wraps an externally-trained model, verified leakage-safe via a mutation
  test (shocking test-period prices 10x and confirming training-period
  predictions are unaffected).
- **A three-way evaluation harness**
  (`scripts/run_phase2_evaluation.py`) comparing XGBoost against the two
  Phase 1 rule-based strategies on identical, matched out-of-sample
  windows, across three independent split dates and two class-weighting
  schemes.

## The investigation, in order

**1. First single-split result looked promising.** BTC-USD XGBoost showed
Sharpe 1.10, profit factor 1.43, win rate 60% — and, importantly, the
unrealized-P&L diagnostic (built in Phase 1) confirmed this was mostly
*realized*, closed-trade profit, not an equity-curve mirage like the
Phase 1 momentum strategies.

**2. The classifier's own metrics told a less flattering story.** Test
accuracy was only 49-52% across all three tickers — barely better than
guessing the majority class. Per-class precision/recall revealed the model
had **0% precision and 0% recall on the flat class**, despite 44-52 real
flat-labeled test examples per ticker. The model had collapsed to a binary
up/down classifier.

**3. Balanced class weighting fixed the flat-class collapse — at a real
cost.** Adding `sample_weight` via `sklearn`'s `"balanced"` scheme gave the
flat class real (if weak) precision/recall. But test accuracy *dropped*
substantially on every ticker (e.g. 0.52 → 0.35-0.41), and the majority
"up" class's recall collapsed from ~0.85 down to ~0.45-0.49. Net effect: a
worse classifier, not a better-balanced one.

**4. Split-date robustness testing was the deciding check.** Training and
evaluating at three different split fractions (0.55 / 0.65 / 0.70) showed
the original promising BTC-USD result was **not reproducible** — only one
of three splits showed a real edge (profit factor >1, mostly realized
P&L); the other two were flat-to-negative. The apparent edge found at a
single split date was very likely a fragile artifact of that specific
train/test boundary, not a stable, learnable pattern.

**5. A moderated class-weighting cap (2x instead of full "balanced") was
tested as a bounded follow-up.** It did not restore any flat-class
predictive skill (0%/0% precision/recall persisted across every ticker and
split under the capped scheme too) and produced mixed, inconsistent
trading results relative to full balancing — better on SPY, worse on
AAPL, split on BTC-USD. No configuration tested produced a profit factor
consistently above 1.0 across all three split dates on any asset.

## The honest conclusion

**Across two weighting schemes, three independent split dates, and three
assets, this XGBoost approach — this feature set, these labels, this
model configuration — did not demonstrate a robust, split-independent
trading edge.** The pattern of results (decent training accuracy,
materially worse held-out accuracy, no configuration stable across splits)
is consistent with the underlying features carrying weak or no real
predictive signal for this label definition, rather than a fixable
modeling defect.

This is reported as the actual Phase 2 finding, not softened. It does not
mean the infrastructure built in Phase 2 is worthless — the leakage-safety
guarantees, the class-imbalance diagnosis, and the split-robustness
methodology are the reusable, valuable output. A different feature set,
label definition, or prediction target could be tested against this same
pipeline in the future without re-deriving any of this rigor.

## What this rules in and out for future work

**Ruled out (for now, not permanently):**
- 3-class directional classification (`{-1, 0, 1}` from a `pct_change`
  threshold) with this exact feature set — tested thoroughly, no robust
  edge found.
- Naive class-weighting as a fix for the flat-class collapse — it trades
  one problem for another rather than resolving it.

**Worth trying later, if revisited:**
- **Regression instead of classification** — predicting forward return
  magnitude rather than a discretized direction. A model that can't
  classify direction confidently might still usefully rank the *size* of
  expected moves; this is a different hypothesis, not a rehash.
- **A different label definition** — the current 5-day forward return
  threshold (0.002) was not itself swept or tuned; a different horizon or
  threshold might change what signal is learnable, though this risks
  turning into unbounded hyperparameter search if not scoped tightly.
- **More or different features** — the current feature set is entirely
  price/volume-derived technical indicators; no external data (news
  sentiment, macro, on-chain) was included, and the original project scope
  always treated those as lower-priority, later additions.

**Not recommended:** jumping straight to deeper models (LSTM/Transformer)
as the next step. The evidence here — weak generalization on a small
dataset — is exactly the failure mode deep learning tends to make worse,
not better, and this was deprioritized from the start of the project for
that reason.

## Where the platform's real strength lies, demonstrated across Phases 1-2

Both phases converged on the same lesson: **this platform's most valuable
capability is not any single strategy's returns, but its demonstrated
ability to correctly identify when a result is real versus an artifact.**
Phase 1 caught an equity-curve mirage that would have otherwise looked like
a strong strategy. Phase 2 caught a fragile, non-reproducible single-split
result before it was overclaimed. That is the harder, more valuable
engineering problem, and it is what this project set out to build.
