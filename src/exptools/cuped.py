"""CUPED variance reduction (Deng et al., 2013).

Adjusts the experiment metric with a pre-experiment covariate:
``Y_adj = Y - theta * (X - mean(X))`` with ``theta = cov(Y, X) / var(X)``.
Randomization makes the adjustment unbiased for the treatment effect while
removing the variance explained by the covariate (a factor of 1 - corr^2).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike


@dataclass(frozen=True)
class CupedResult:
    adjusted: np.ndarray
    theta: float
    variance_reduction_pct: float


def cuped_adjust(metric: ArrayLike, covariate: ArrayLike) -> CupedResult:
    """Return the CUPED-adjusted metric; theta is estimated from the pooled data."""
    y = np.asarray(metric, dtype=float)
    x = np.asarray(covariate, dtype=float)
    if y.shape != x.shape or y.ndim != 1:
        raise ValueError("metric and covariate must be 1-D arrays of equal length")
    if len(y) < 3:
        raise ValueError("need at least 3 observations")

    var_x = float(np.var(x, ddof=1))
    if var_x == 0.0:
        # A constant covariate carries no information: adjustment is a no-op.
        return CupedResult(adjusted=y.copy(), theta=0.0, variance_reduction_pct=0.0)

    theta = float(np.cov(y, x, ddof=1)[0, 1] / var_x)
    adjusted = y - theta * (x - float(x.mean()))

    var_y = float(np.var(y, ddof=1))
    var_adj = float(np.var(adjusted, ddof=1))
    reduction = 100.0 * (1.0 - var_adj / var_y) if var_y else 0.0
    return CupedResult(adjusted=adjusted, theta=theta, variance_reduction_pct=round(reduction, 4))
