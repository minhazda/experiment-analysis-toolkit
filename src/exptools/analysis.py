"""Fixed-horizon effect estimation with confidence intervals."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy import stats


@dataclass(frozen=True)
class EffectEstimate:
    absolute_effect: float
    relative_effect_pct: float
    ci_low: float
    ci_high: float
    p_value: float
    n_treatment: int
    n_control: int


def analyze_means(
    treatment: ArrayLike, control: ArrayLike, *, alpha: float = 0.05
) -> EffectEstimate:
    """Welch two-sample comparison of means with a (1-alpha) CI on the difference."""
    t = np.asarray(treatment, dtype=float)
    c = np.asarray(control, dtype=float)
    if len(t) < 2 or len(c) < 2:
        raise ValueError("need at least 2 observations per arm")

    diff = float(t.mean() - c.mean())
    se = _welch_se(t, c)
    dof = _welch_dof(t, c)
    quantile = float(stats.t.ppf(1 - alpha / 2, dof))
    p_value = float(stats.ttest_ind(t, c, equal_var=False).pvalue)
    base = float(c.mean())
    return EffectEstimate(
        absolute_effect=diff,
        relative_effect_pct=100.0 * diff / base if base else float("nan"),
        ci_low=diff - quantile * se,
        ci_high=diff + quantile * se,
        p_value=p_value,
        n_treatment=len(t),
        n_control=len(c),
    )


def analyze_proportions(
    successes_treatment: int,
    n_treatment: int,
    successes_control: int,
    n_control: int,
    *,
    alpha: float = 0.05,
) -> EffectEstimate:
    """Two-proportion z comparison with a Wald CI on the difference."""
    if n_treatment < 1 or n_control < 1:
        raise ValueError("both arms need observations")
    if not 0 <= successes_treatment <= n_treatment or not 0 <= successes_control <= n_control:
        raise ValueError("successes cannot exceed n")

    p_t = successes_treatment / n_treatment
    p_c = successes_control / n_control
    diff = p_t - p_c
    se = float(np.sqrt(p_t * (1 - p_t) / n_treatment + p_c * (1 - p_c) / n_control))
    pooled = (successes_treatment + successes_control) / (n_treatment + n_control)
    se_null = float(np.sqrt(pooled * (1 - pooled) * (1 / n_treatment + 1 / n_control)))
    z = diff / se_null if se_null else 0.0
    quantile = float(stats.norm.ppf(1 - alpha / 2))
    return EffectEstimate(
        absolute_effect=diff,
        relative_effect_pct=100.0 * diff / p_c if p_c else float("nan"),
        ci_low=diff - quantile * se,
        ci_high=diff + quantile * se,
        p_value=float(2 * stats.norm.sf(abs(z))),
        n_treatment=n_treatment,
        n_control=n_control,
    )


def _welch_se(t: np.ndarray, c: np.ndarray) -> float:
    return float(np.sqrt(t.var(ddof=1) / len(t) + c.var(ddof=1) / len(c)))


def _welch_dof(t: np.ndarray, c: np.ndarray) -> float:
    vt, vc = t.var(ddof=1) / len(t), c.var(ddof=1) / len(c)
    return float((vt + vc) ** 2 / (vt**2 / (len(t) - 1) + vc**2 / (len(c) - 1)))
