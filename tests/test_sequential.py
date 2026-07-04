"""mSPRT: always-valid error control under the null, power under the alternative."""

from __future__ import annotations

import numpy as np

from exptools.sequential import msprt_normal

ALPHA = 0.05


def test_type_i_error_controlled_under_continuous_peeking() -> None:
    """Peek every 100 obs up to 2000 under H0: family-wise FPR must stay <= alpha."""
    rng = np.random.default_rng(7)
    n_sims = 400
    false_positives = 0
    for _ in range(n_sims):
        treatment = rng.normal(0, 1, 2000)
        control = rng.normal(0, 1, 2000)
        for n in range(100, 2001, 100):  # peek 20 times per experiment
            result = msprt_normal(
                float(treatment[:n].mean()), float(control[:n].mean()), 1.0, n, alpha=ALPHA
            )
            if result.reject_null:
                false_positives += 1
                break
    fpr = false_positives / n_sims
    assert fpr <= ALPHA + 0.02, f"sequential FPR {fpr} exceeds alpha"


def test_detects_a_real_effect() -> None:
    rng = np.random.default_rng(11)
    detected = 0
    n_sims = 100
    for _ in range(n_sims):
        treatment = rng.normal(0.3, 1, 3000)  # true lift: 0.3 SD
        control = rng.normal(0.0, 1, 3000)
        for n in range(100, 3001, 100):
            result = msprt_normal(
                float(treatment[:n].mean()), float(control[:n].mean()), 1.0, n, alpha=ALPHA
            )
            if result.reject_null:
                detected += 1
                break
    assert detected / n_sims >= 0.8


def test_p_value_is_valid_probability() -> None:
    result = msprt_normal(0.1, 0.0, 1.0, 500)
    assert 0.0 < result.p_value <= 1.0
