"""Bayesian A/B analysis — Beta-Binomial conjugate update.

With a Beta(α, β) prior and observed (n, x), the posterior is Beta(α+x, β+n-x).
We compute P(treatment > control) and expected loss via Monte Carlo sampling
from the two posteriors.

Deterministic via numpy's seeded RNG so the same payload always returns the
same numbers.
"""

from __future__ import annotations

import numpy as np


def beta_binomial_posterior(
    control_n: int,
    control_conversions: int,
    treatment_n: int,
    treatment_conversions: int,
    prior_alpha: float = 1.0,
    prior_beta: float = 1.0,
    draws: int = 20_000,
    seed: int = 42,
) -> dict:
    if control_n <= 0 or treatment_n <= 0:
        raise ValueError("sample sizes must be > 0")
    if not (0 <= control_conversions <= control_n):
        raise ValueError("control_conversions out of range")
    if not (0 <= treatment_conversions <= treatment_n):
        raise ValueError("treatment_conversions out of range")
    if prior_alpha <= 0 or prior_beta <= 0:
        raise ValueError("prior shape parameters must be > 0")
    if draws < 100:
        raise ValueError("draws must be >= 100")

    a_c = prior_alpha + control_conversions
    b_c = prior_beta + (control_n - control_conversions)
    a_t = prior_alpha + treatment_conversions
    b_t = prior_beta + (treatment_n - treatment_conversions)

    rng = np.random.default_rng(seed)
    s_c = rng.beta(a_c, b_c, size=draws)
    s_t = rng.beta(a_t, b_t, size=draws)

    prob_t_better = float(np.mean(s_t > s_c))
    # Expected loss = E[max(0, p_other - p_chosen)]
    loss_if_choose_treatment = float(np.mean(np.maximum(0.0, s_c - s_t)))
    loss_if_choose_control = float(np.mean(np.maximum(0.0, s_t - s_c)))

    rel_lift = np.where(s_c > 0, (s_t - s_c) / s_c, 0.0)
    rel_lift_sorted = np.sort(rel_lift)
    ci_low = float(rel_lift_sorted[int(0.025 * draws)])
    ci_high = float(rel_lift_sorted[int(0.975 * draws)])
    rel_median = float(rel_lift_sorted[draws // 2])

    return {
        "post_control": {
            "alpha": a_c,
            "beta": b_c,
            "mean": a_c / (a_c + b_c),
            "std": float(np.sqrt(a_c * b_c / ((a_c + b_c) ** 2 * (a_c + b_c + 1)))),
        },
        "post_treatment": {
            "alpha": a_t,
            "beta": b_t,
            "mean": a_t / (a_t + b_t),
            "std": float(np.sqrt(a_t * b_t / ((a_t + b_t) ** 2 * (a_t + b_t + 1)))),
        },
        "prob_treatment_better": prob_t_better,
        "expected_loss_choose_treatment": loss_if_choose_treatment,
        "expected_loss_choose_control": loss_if_choose_control,
        "relative_lift_median": rel_median,
        "relative_lift_ci_95": [ci_low, ci_high],
        "draws": draws,
        "seed": seed,
    }
