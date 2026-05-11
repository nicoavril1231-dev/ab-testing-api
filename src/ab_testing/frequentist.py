"""Frequentist analyzer — two-proportion z-test with confidence interval.

The test statistic uses pooled variance (standard for the null hypothesis
that p1 = p2). The confidence interval uses unpooled variance, which is the
standard convention for difference-of-proportions intervals.
"""

from __future__ import annotations

import math
from typing import Literal

from scipy.stats import norm

Sides = Literal["two-sided", "one-sided"]


def two_proportion_z_test(
    control_n: int,
    control_conversions: int,
    treatment_n: int,
    treatment_conversions: int,
    alpha: float = 0.05,
    sides: Sides = "two-sided",
) -> dict:
    if control_n <= 0 or treatment_n <= 0:
        raise ValueError("sample sizes must be > 0")
    if not (0 <= control_conversions <= control_n):
        raise ValueError("control_conversions out of range")
    if not (0 <= treatment_conversions <= treatment_n):
        raise ValueError("treatment_conversions out of range")

    n_c, x_c = control_n, control_conversions
    n_t, x_t = treatment_n, treatment_conversions
    p_c = x_c / n_c
    p_t = x_t / n_t
    diff = p_t - p_c

    # Test statistic: pooled SE
    pooled = (x_c + x_t) / (n_c + n_t)
    se_pooled = math.sqrt(pooled * (1 - pooled) * (1 / n_c + 1 / n_t)) if pooled > 0 else 0.0
    z = diff / se_pooled if se_pooled > 0 else 0.0
    p_one = 1.0 - float(norm.cdf(abs(z)))
    p_value = 2 * p_one if sides == "two-sided" else p_one

    # Confidence interval: unpooled SE
    se_unpooled = math.sqrt(p_c * (1 - p_c) / n_c + p_t * (1 - p_t) / n_t)
    z_crit = float(norm.ppf(1 - alpha / (2 if sides == "two-sided" else 1)))
    return {
        "p_control": p_c,
        "p_treatment": p_t,
        "absolute_lift": diff,
        "relative_lift": (diff / p_c) if p_c > 0 else 0.0,
        "z": z,
        "p_value": p_value,
        "ci_lower": diff - z_crit * se_unpooled,
        "ci_upper": diff + z_crit * se_unpooled,
        "alpha": alpha,
        "sides": sides,
        "significant": p_value < alpha,
    }
