"""Power analysis: closed-form sanity + property-based monotonicity."""

from __future__ import annotations

import pytest
from hypothesis import given
from hypothesis import strategies as st

from exptools.power import sample_size_means, sample_size_proportions


def test_known_textbook_value() -> None:
    # Detecting 0.5 SD at alpha=0.05, power=0.8 needs ~63-64 per arm.
    n = sample_size_means(effect=0.5, std=1.0)
    assert 62 <= n <= 65


def test_proportions_known_value() -> None:
    # 10% -> 12% conversion, alpha=0.05, power=0.8: ~3800-4000 per arm.
    n = sample_size_proportions(0.10, 0.12)
    assert 3500 <= n <= 4200


@given(
    effect=st.floats(0.05, 2.0),
    std=st.floats(0.1, 10.0),
)
def test_bigger_effects_need_fewer_samples(effect: float, std: float) -> None:
    n_small = sample_size_means(effect=effect, std=std)
    n_large = sample_size_means(effect=effect * 2, std=std)
    assert n_large <= n_small


@given(power=st.floats(0.5, 0.99))
def test_more_power_needs_more_samples(power: float) -> None:
    base = sample_size_means(effect=0.3, std=1.0, power=0.5)
    assert sample_size_means(effect=0.3, std=1.0, power=power) >= base


def test_zero_effect_rejected() -> None:
    with pytest.raises(ValueError):
        sample_size_proportions(0.1, 0.1)
