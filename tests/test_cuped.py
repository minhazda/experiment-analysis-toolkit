"""CUPED: variance never increases, effect estimate stays unbiased."""

from __future__ import annotations

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from exptools.cuped import cuped_adjust


def _correlated(n: int, corr: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.normal(10, 2, n)
    noise = rng.normal(0, 2, n)
    y = corr * x + np.sqrt(max(1 - corr**2, 0)) * noise
    return y, x


def test_variance_reduction_matches_correlation() -> None:
    """With corr ~0.8, CUPED should remove ~corr^2 ~64% of variance."""
    y, x = _correlated(20_000, corr=0.8, seed=7)
    result = cuped_adjust(y, x)
    assert 55 <= result.variance_reduction_pct <= 72


@settings(max_examples=50)
@given(seed=st.integers(0, 10_000), corr=st.floats(-0.95, 0.95))
def test_adjusted_variance_never_exceeds_raw(seed: int, corr: float) -> None:
    y, x = _correlated(500, corr=corr, seed=seed)
    result = cuped_adjust(y, x)
    assert np.var(result.adjusted, ddof=1) <= np.var(y, ddof=1) + 1e-9


def test_treatment_effect_preserved() -> None:
    """CUPED must not distort the between-arm difference (covariate is pre-period)."""
    rng = np.random.default_rng(11)
    n = 50_000
    pre = rng.normal(100, 15, 2 * n)
    outcome = pre + rng.normal(0, 10, 2 * n)
    outcome[:n] += 2.0  # true effect on the treatment half

    adjusted = cuped_adjust(outcome, pre).adjusted
    raw_diff = outcome[:n].mean() - outcome[n:].mean()
    adj_diff = adjusted[:n].mean() - adjusted[n:].mean()
    assert abs(adj_diff - raw_diff) < 0.2
    assert abs(adj_diff - 2.0) < 0.3


def test_constant_covariate_is_noop() -> None:
    y = np.array([1.0, 2.0, 3.0, 4.0])
    result = cuped_adjust(y, np.ones(4))
    assert result.theta == 0.0
    assert (result.adjusted == y).all()
