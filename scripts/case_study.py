"""Worked case study: did the new forecasting model reduce stockouts?

Simulates a 60-store rollout (stores randomized 50/50, new demand-forecasting
model vs old) with a known ground-truth effect, then answers the questions an
experimenter actually faces:

1. How many store-days do we need? (power analysis)
2. Can we use last quarter's stockout rate to shrink the experiment? (CUPED)
3. Can we stop early without lying to ourselves? (mSPRT sequential test)
4. What's the effect and the interval we report? (Welch analysis)

Run: python scripts/case_study.py [--seed 7]
"""

from __future__ import annotations

import argparse

import numpy as np

from exptools import (
    analyze_means,
    cuped_adjust,
    msprt_normal,
    sample_size_means,
)

TRUE_EFFECT = -0.8  # the new model removes 0.8 stockouts per store-week
STD = 3.0


def main(seed: int) -> None:
    rng = np.random.default_rng(seed)

    print("== 1) Power: how long must the experiment run? ==")
    n_needed = sample_size_means(effect=abs(TRUE_EFFECT), std=STD, alpha=0.05, power=0.8)
    print(f"per-arm store-weeks for 80% power: {n_needed}")

    # Simulate the rollout: store quality drives both last quarter's stockouts
    # (the covariate) and the experiment outcome.
    n = n_needed
    store_quality_t = rng.normal(10, 2.5, n)
    store_quality_c = rng.normal(10, 2.5, n)
    pre_period_t = store_quality_t + rng.normal(0, 1, n)
    pre_period_c = store_quality_c + rng.normal(0, 1, n)
    outcome_t = store_quality_t + rng.normal(0, 1.5, n) + TRUE_EFFECT
    outcome_c = store_quality_c + rng.normal(0, 1.5, n)

    print("\n== 2) CUPED: shrink the variance with pre-period data ==")
    outcome = np.concatenate([outcome_t, outcome_c])
    pre = np.concatenate([pre_period_t, pre_period_c])
    cuped = cuped_adjust(outcome, pre)
    print(f"variance reduction: {cuped.variance_reduction_pct:.1f}% (theta={cuped.theta:.3f})")
    adj_t, adj_c = cuped.adjusted[:n], cuped.adjusted[n:]

    print("\n== 3) Sequential: could we have stopped early? ==")
    variance = float(np.var(cuped.adjusted, ddof=1))
    for fraction in (0.25, 0.5, 0.75, 1.0):
        k = max(int(n * fraction), 2)
        result = msprt_normal(
            float(adj_t[:k].mean()), float(adj_c[:k].mean()), variance, k, alpha=0.05
        )
        verdict = "STOP - effect confirmed" if result.reject_null else "keep collecting"
        print(f"at {int(fraction * 100):3d}% of data (n={k}): p={result.p_value:.4f} -> {verdict}")

    print("\n== 4) Final read-out ==")
    naive = analyze_means(outcome_t, outcome_c)
    adjusted = analyze_means(adj_t, adj_c)
    print(
        f"naive:  effect={naive.absolute_effect:+.3f} "
        f"CI=[{naive.ci_low:+.3f}, {naive.ci_high:+.3f}] p={naive.p_value:.4f}"
    )
    print(
        f"CUPED:  effect={adjusted.absolute_effect:+.3f} "
        f"CI=[{adjusted.ci_low:+.3f}, {adjusted.ci_high:+.3f}] p={adjusted.p_value:.4f}"
    )
    print(f"truth:  {TRUE_EFFECT:+.3f} (simulated)")
    ci_naive = naive.ci_high - naive.ci_low
    ci_adj = adjusted.ci_high - adjusted.ci_low
    print(
        f"CI width: {ci_naive:.3f} -> {ci_adj:.3f} ({100 * (1 - ci_adj / ci_naive):.0f}% tighter)"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=7)
    main(parser.parse_args().seed)
