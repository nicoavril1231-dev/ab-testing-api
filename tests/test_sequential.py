"""Sequential testing tests."""

from __future__ import annotations

import pytest

from ab_testing.sequential import obf_boundaries, pocock_boundary, simulate_inflated_alpha


def test_pocock_boundary_single_look_equals_z_alpha():
    """At K=1, Pocock = z_{0.025} = 1.96."""
    assert pocock_boundary(1, alpha=0.05) == pytest.approx(1.96, abs=0.01)


def test_pocock_increases_with_looks():
    boundaries = [pocock_boundary(k, alpha=0.05) for k in range(1, 11)]
    for a, b in zip(boundaries, boundaries[1:], strict=False):
        assert b > a  # Pocock grows monotonically with K


def test_obf_first_look_is_strictest():
    """OBF starts very conservative and relaxes."""
    obf = obf_boundaries(5, alpha=0.05)
    assert obf[0] > obf[-1]
    assert obf[-1] == pytest.approx(2.04, abs=0.05)  # ~final-look OBF


def test_naive_peeking_inflates_alpha():
    """5 looks at α=0.05 → empirical Type I error ~14% (well above 5%)."""
    out = simulate_inflated_alpha(n_looks=5, alpha=0.05, n_sims=10_000, seed=42)
    assert 0.10 < out["alpha_inflated"] < 0.20


def test_single_look_alpha_not_inflated():
    """K=1 → empirical α ≈ nominal α (within Monte Carlo noise)."""
    out = simulate_inflated_alpha(n_looks=1, alpha=0.05, n_sims=10_000, seed=42)
    assert abs(out["alpha_inflated"] - 0.05) < 0.01


def test_invalid_n_looks_raises():
    with pytest.raises(ValueError):
        pocock_boundary(0)
    with pytest.raises(ValueError):
        obf_boundaries(20)
    with pytest.raises(ValueError):
        simulate_inflated_alpha(n_looks=15)


def test_trajectories_returned_for_visualisation():
    out = simulate_inflated_alpha(n_looks=4, alpha=0.05, n_sims=1000, seed=42)
    assert len(out["sample_trajectories"]) == 10
    for traj in out["sample_trajectories"]:
        assert len(traj) == 4
