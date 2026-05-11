"""Sample-size unit tests, anchored to textbook reference values."""

from __future__ import annotations

import pytest

from ab_testing.sample_size import power, power_curve, required_sample_size


def test_classic_5pct_baseline_10pct_lift():
    """Evan Miller calculator reference: baseline 5%, 10% relative lift, α=5%, power=80%, two-sided.

    Reference value: n_per_arm ≈ 31,000 (varies 30k–32k depending on the exact
    pooled-vs-unpooled SE convention).
    """
    out = required_sample_size(baseline=0.05, mde=0.10, alpha=0.05, power=0.80)
    assert 29_000 < out["n_per_arm"] < 33_000


def test_smaller_mde_needs_more_users_quadratically():
    """Halving the MDE quadruples sample size (roughly)."""
    big = required_sample_size(baseline=0.10, mde=0.10)
    small = required_sample_size(baseline=0.10, mde=0.05)
    ratio = small["n_per_arm"] / big["n_per_arm"]
    assert 3.5 < ratio < 4.5


def test_one_sided_smaller_than_two_sided():
    two = required_sample_size(baseline=0.10, mde=0.10, sides="two-sided")
    one = required_sample_size(baseline=0.10, mde=0.10, sides="one-sided")
    assert one["n_per_arm"] < two["n_per_arm"]


def test_higher_power_needs_more_users():
    a = required_sample_size(baseline=0.10, mde=0.10, power=0.80)
    b = required_sample_size(baseline=0.10, mde=0.10, power=0.95)
    assert b["n_per_arm"] > a["n_per_arm"]


def test_invalid_baseline_raises():
    with pytest.raises(ValueError):
        required_sample_size(baseline=0.0, mde=0.10)
    with pytest.raises(ValueError):
        required_sample_size(baseline=1.0, mde=0.10)


def test_zero_mde_raises():
    with pytest.raises(ValueError):
        required_sample_size(baseline=0.10, mde=0.0)


def test_power_at_required_n_is_at_least_target():
    """If we computed n for power=0.80, then power(n) should be ≥ 0.80."""
    out = required_sample_size(baseline=0.10, mde=0.20, power=0.80)
    p = power(baseline=0.10, mde=0.20, n_per_arm=out["n_per_arm"])
    assert p >= 0.80


def test_power_curve_is_monotonic_increasing():
    pts = power_curve(baseline=0.10, mde=0.20, n_min=100, n_max=10_000, n_steps=15)
    powers = [p["power"] for p in pts]
    # Non-decreasing
    for a, b in zip(powers, powers[1:], strict=False):
        assert b + 1e-9 >= a
