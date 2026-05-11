"""Sample-size calculator for a two-proportion z-test.

Pooled-variance formula:

    p̄ = (p0 + p1) / 2
    n = (z_{α/k}·√(2·p̄·(1-p̄)) + z_β·√(p0(1-p0) + p1(1-p1)))² / (p1 - p0)²

where k=2 for two-sided, k=1 for one-sided. Identical to the formula used
by Evan Miller's calculator and statsmodels.stats.proportion.power_proportions_2indep.
"""

from __future__ import annotations

import math
from typing import Literal

from scipy.stats import norm

Sides = Literal["two-sided", "one-sided"]


def _z_alpha(alpha: float, sides: Sides) -> float:
    return float(norm.ppf(1 - alpha / (2 if sides == "two-sided" else 1)))


def required_sample_size(
    baseline: float,
    mde: float,
    alpha: float = 0.05,
    power: float = 0.80,
    sides: Sides = "two-sided",
) -> dict:
    """Compute required sample size per arm + derived quantities.

    Parameters
    ----------
    baseline : float in (0,1)
        Current conversion rate (p0).
    mde : float
        Minimum detectable effect, expressed as relative lift (e.g. 0.10 = 10%).
    alpha, power : floats in (0,1)
    sides : "two-sided" or "one-sided"

    Returns
    -------
    dict with keys: n_per_arm, n_total, p0, p1, absolute_lift.
    """
    if not 0 < baseline < 1:
        raise ValueError("baseline must be in (0,1)")
    if mde == 0:
        raise ValueError("mde must be non-zero")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0,1)")
    if not 0 < power < 1:
        raise ValueError("power must be in (0,1)")

    p0 = baseline
    p1 = min(0.999999, max(0.000001, baseline * (1 + mde)))
    diff = abs(p1 - p0)
    pooled = (p0 + p1) / 2
    z_alpha = _z_alpha(alpha, sides)
    z_beta = float(norm.ppf(power))
    term1 = z_alpha * math.sqrt(2 * pooled * (1 - pooled))
    term2 = z_beta * math.sqrt(p0 * (1 - p0) + p1 * (1 - p1))
    n = math.ceil(((term1 + term2) ** 2) / (diff * diff))
    return {
        "n_per_arm": int(n),
        "n_total": int(2 * n),
        "p0": p0,
        "p1": p1,
        "absolute_lift": p1 - p0,
    }


def power(
    baseline: float,
    mde: float,
    n_per_arm: int,
    alpha: float = 0.05,
    sides: Sides = "two-sided",
) -> float:
    """Power of a two-proportion z-test at the given n per arm.

    Inverse of `required_sample_size` — useful for power curves and MDE
    exploration.
    """
    p0 = baseline
    p1 = min(0.999999, max(0.000001, baseline * (1 + mde)))
    diff = abs(p1 - p0)
    pooled = (p0 + p1) / 2
    z_alpha = _z_alpha(alpha, sides)
    num = math.sqrt(n_per_arm) * diff - z_alpha * math.sqrt(2 * pooled * (1 - pooled))
    den = math.sqrt(p0 * (1 - p0) + p1 * (1 - p1))
    z_beta = num / den
    return float(max(0.0, min(1.0, norm.cdf(z_beta))))


def power_curve(
    baseline: float,
    mde: float,
    n_min: int,
    n_max: int,
    n_steps: int = 30,
    alpha: float = 0.05,
    sides: Sides = "two-sided",
) -> list[dict]:
    """Power curve: list of (n_per_arm, power) tuples evenly spaced over [n_min, n_max]."""
    if n_min < 1 or n_max < n_min or n_steps < 2:
        raise ValueError("invalid range")
    step = max(1, (n_max - n_min) // (n_steps - 1))
    out = []
    n = n_min
    while n <= n_max:
        out.append({"n_per_arm": int(n), "power": power(baseline, mde, int(n), alpha, sides)})
        n += step
    return out
