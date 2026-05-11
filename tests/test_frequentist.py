"""Frequentist analyzer tests."""

from __future__ import annotations

import pytest

from ab_testing.frequentist import two_proportion_z_test


def test_known_significant_lift():
    """8,000 vs 8,000 with 400 vs 480 conversions (5% vs 6%) — should be significant."""
    out = two_proportion_z_test(
        control_n=8000, control_conversions=400,
        treatment_n=8000, treatment_conversions=480,
    )
    assert out["significant"]
    assert out["p_value"] < 0.05
    assert out["relative_lift"] == pytest.approx(0.20, abs=0.01)


def test_known_non_significant():
    """1,000 vs 1,000 with 100 vs 110 — not significant (p ≈ 0.46)."""
    out = two_proportion_z_test(
        control_n=1000, control_conversions=100,
        treatment_n=1000, treatment_conversions=110,
    )
    assert not out["significant"]
    assert out["p_value"] > 0.05


def test_ci_brackets_point_estimate():
    out = two_proportion_z_test(
        control_n=5000, control_conversions=500,
        treatment_n=5000, treatment_conversions=550,
    )
    assert out["ci_lower"] <= out["absolute_lift"] <= out["ci_upper"]


def test_one_sided_smaller_p_value_in_correct_direction():
    """If treatment > control, one-sided p-value should be ~half the two-sided."""
    two = two_proportion_z_test(
        control_n=5000, control_conversions=500,
        treatment_n=5000, treatment_conversions=550,
        sides="two-sided",
    )
    one = two_proportion_z_test(
        control_n=5000, control_conversions=500,
        treatment_n=5000, treatment_conversions=550,
        sides="one-sided",
    )
    assert one["p_value"] == pytest.approx(two["p_value"] / 2, abs=1e-6)


def test_invalid_inputs_raise():
    with pytest.raises(ValueError):
        two_proportion_z_test(0, 0, 100, 10)
    with pytest.raises(ValueError):
        two_proportion_z_test(100, 200, 100, 10)  # conversions > n
    with pytest.raises(ValueError):
        two_proportion_z_test(100, -1, 100, 10)  # negative
