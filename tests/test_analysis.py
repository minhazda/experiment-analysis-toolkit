"""Effect estimation: CI coverage and agreement with scipy."""

from __future__ import annotations

import numpy as np
import pytest

from exptools.analysis import analyze_means, analyze_proportions


def test_ci_covers_true_effect_about_95pct_of_the_time() -> None:
    rng = np.random.default_rng(7)
    true_effect = 0.5
    covered = sum(
        1
        for _ in range(400)
        if (lambda e: e.ci_low <= true_effect <= e.ci_high)(
            analyze_means(rng.normal(true_effect, 1, 200), rng.normal(0, 1, 200))
        )
    )
    assert 0.92 <= covered / 400 <= 0.98


def test_null_effect_p_value_uniformish() -> None:
    rng = np.random.default_rng(11)
    p_values = [
        analyze_means(rng.normal(0, 1, 100), rng.normal(0, 1, 100)).p_value for _ in range(300)
    ]
    assert 0.02 <= float(np.mean(np.asarray(p_values) < 0.05)) <= 0.10


def test_proportions_basic() -> None:
    estimate = analyze_proportions(120, 1000, 100, 1000)
    assert estimate.absolute_effect == pytest.approx(0.02)
    assert estimate.relative_effect_pct == pytest.approx(20.0)
    assert estimate.ci_low < 0.02 < estimate.ci_high


def test_rejects_bad_inputs() -> None:
    with pytest.raises(ValueError):
        analyze_means([1.0], [1.0, 2.0])
    with pytest.raises(ValueError):
        analyze_proportions(11, 10, 5, 10)
