"""Always-valid sequential testing via the mixture SPRT (mSPRT).

Peeking at a fixed-horizon test inflates false positives; the mSPRT
(Johari et al., 2017) yields a p-value that is valid at *every* interim look,
so an experiment can stop the moment the boundary is crossed.

Implementation: two-sample normal mean difference with a normal mixture prior
of variance ``tau**2`` over the effect. The likelihood-ratio has the closed
form used below; ``p_n = min(1, 1 / Lambda_n)`` is an always-valid p-value.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class SequentialResult:
    lambda_n: float
    p_value: float
    reject_null: bool
    n_per_arm: int


def msprt_normal(
    mean_treatment: float,
    mean_control: float,
    variance: float,
    n_per_arm: int,
    *,
    tau: float = 1.0,
    alpha: float = 0.05,
) -> SequentialResult:
    """One interim look at a two-sample mean difference.

    ``variance`` is the (known or plugged-in) per-observation variance;
    ``tau`` is the mixture scale — larger favours detecting larger effects.
    """
    if variance <= 0 or n_per_arm < 1:
        raise ValueError("variance must be positive and n_per_arm >= 1")
    if not 0 < alpha < 1 or tau <= 0:
        raise ValueError("alpha in (0,1) and tau > 0 required")

    delta = mean_treatment - mean_control
    # Variance of the difference of two sample means.
    v_n = 2.0 * variance / n_per_arm
    # Mixture likelihood ratio for H0: delta = 0 vs the N(0, tau^2) mixture.
    log_lambda = 0.5 * math.log(v_n / (v_n + tau**2)) + (
        delta**2 * tau**2 / (2.0 * v_n * (v_n + tau**2))
    )
    lambda_n = math.exp(log_lambda)
    p_value = min(1.0, 1.0 / lambda_n)
    return SequentialResult(
        lambda_n=lambda_n,
        p_value=p_value,
        reject_null=p_value <= alpha,
        n_per_arm=n_per_arm,
    )
