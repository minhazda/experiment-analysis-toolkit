"""Pre-experiment power analysis (normal approximation, two-sided tests).

Standard closed forms: n per arm such that a two-sample test at level
``alpha`` detects the given effect with probability ``power``.
"""

from __future__ import annotations

import math

from scipy.stats import norm


def _z(alpha: float, power: float) -> float:
    if not 0 < alpha < 1 or not 0 < power < 1:
        raise ValueError("alpha and power must be in (0, 1)")
    return float(norm.ppf(1 - alpha / 2) + norm.ppf(power))


def sample_size_means(effect: float, std: float, *, alpha: float = 0.05, power: float = 0.8) -> int:
    """Per-arm n to detect a difference in means of ``effect`` given ``std``."""
    if effect <= 0 or std <= 0:
        raise ValueError("effect and std must be positive")
    z = _z(alpha, power)
    return math.ceil(2 * (z * std / effect) ** 2)


def sample_size_proportions(
    p_control: float, p_treatment: float, *, alpha: float = 0.05, power: float = 0.8
) -> int:
    """Per-arm n to detect the difference between two conversion rates."""
    if not 0 < p_control < 1 or not 0 < p_treatment < 1:
        raise ValueError("proportions must be in (0, 1)")
    if p_control == p_treatment:
        raise ValueError("effect is zero: no finite sample size detects it")
    z = _z(alpha, power)
    variance = p_control * (1 - p_control) + p_treatment * (1 - p_treatment)
    return math.ceil(z**2 * variance / (p_treatment - p_control) ** 2)
