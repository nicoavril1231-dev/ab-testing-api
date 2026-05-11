"""Sequential testing — Pocock & O'Brien-Fleming critical boundaries.

Critical values are tabulated for two-sided tests at α = 0.05 (Jennison &
Turnbull, *Group Sequential Methods with Applications to Clinical Trials*,
2000, Tables 2.1 and 2.5). For other α values we scale by the ratio of
z_{α/2} to z_{0.025} — a good approximation in practice.

The simulator computes the empirical Type I error inflation when stopping
the first time |Z| > z_{α/2}, demonstrating the cost of naïve peeking.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm

# Pocock boundaries (constant across looks), two-sided α=0.05.
_POCOCK_005 = {
    1: 1.960, 2: 2.178, 3: 2.289, 4: 2.361, 5: 2.413,
    6: 2.453, 7: 2.485, 8: 2.512, 9: 2.535, 10: 2.555,
}

# O'Brien-Fleming boundaries (decreasing over looks), two-sided α=0.05.
_OBF_005 = {
    1: [1.960],
    2: [2.797, 1.978],
    3: [3.471, 2.454, 2.004],
    4: [4.049, 2.863, 2.337, 2.024],
    5: [4.562, 3.226, 2.633, 2.281, 2.040],
    6: [5.029, 3.557, 2.903, 2.515, 2.249, 2.053],
    7: [5.464, 3.864, 3.155, 2.732, 2.444, 2.231, 2.064],
    8: [5.870, 4.151, 3.390, 2.935, 2.625, 2.398, 2.219, 2.075],
    9: [6.253, 4.421, 3.612, 3.127, 2.797, 2.554, 2.365, 2.213, 2.084],
    10: [6.616, 4.678, 3.823, 3.310, 2.961, 2.703, 2.502, 2.341, 2.209, 2.092],
}


def _scale(alpha: float) -> float:
    """Approximate scaling for non-0.05 alpha."""
    return float(norm.ppf(1 - alpha / 2)) / float(norm.ppf(1 - 0.05 / 2))


def pocock_boundary(n_looks: int, alpha: float = 0.05) -> float:
    if not 1 <= n_looks <= 10:
        raise ValueError("n_looks must be in [1, 10]")
    return _POCOCK_005[n_looks] * _scale(alpha)


def obf_boundaries(n_looks: int, alpha: float = 0.05) -> list[float]:
    if not 1 <= n_looks <= 10:
        raise ValueError("n_looks must be in [1, 10]")
    s = _scale(alpha)
    return [z * s for z in _OBF_005[n_looks]]


def simulate_inflated_alpha(
    n_looks: int,
    alpha: float = 0.05,
    n_sims: int = 5000,
    seed: int = 42,
) -> dict:
    """Monte Carlo: simulate the cumulative z-stat under H₀, stop first time
    |Z| > z_{α/2}. Returns the empirical Type I error rate.
    """
    if not 1 <= n_looks <= 10:
        raise ValueError("n_looks must be in [1, 10]")
    z_alpha = float(norm.ppf(1 - alpha / 2))
    rng = np.random.default_rng(seed)
    increments = rng.standard_normal((n_sims, n_looks))
    cum = np.cumsum(increments, axis=1)
    z_per_look = cum / np.sqrt(np.arange(1, n_looks + 1))[None, :]
    # Reject if ANY look crosses the naïve boundary
    rejected = np.any(np.abs(z_per_look) > z_alpha, axis=1)
    inflated = float(np.mean(rejected))
    # Return 10 sample trajectories for visualisation
    sample_traj = z_per_look[:10].tolist()
    return {
        "n_looks": n_looks,
        "alpha_nominal": alpha,
        "alpha_inflated": inflated,
        "naive_boundary": z_alpha,
        "pocock_boundary": pocock_boundary(n_looks, alpha),
        "obf_boundaries": obf_boundaries(n_looks, alpha),
        "sample_trajectories": sample_traj,
        "n_sims": n_sims,
        "seed": seed,
    }
