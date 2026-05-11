"""Bayesian analyzer tests."""

from __future__ import annotations

import pytest

from ab_testing.bayesian import beta_binomial_posterior


def test_strong_treatment_lift_high_probability():
    out = beta_binomial_posterior(
        control_n=5000, control_conversions=250,
        treatment_n=5000, treatment_conversions=350,
        draws=20_000, seed=42,
    )
    # 5% vs 7% with 5000 obs each → P(B > A) should be essentially 1.
    assert out["prob_treatment_better"] > 0.99


def test_no_lift_probability_near_50pct():
    out = beta_binomial_posterior(
        control_n=5000, control_conversions=500,
        treatment_n=5000, treatment_conversions=500,
        draws=20_000, seed=42,
    )
    assert 0.4 < out["prob_treatment_better"] < 0.6


def test_posterior_alpha_beta_match_conjugate_update():
    out = beta_binomial_posterior(
        control_n=1000, control_conversions=100,
        treatment_n=1000, treatment_conversions=120,
        prior_alpha=2.0, prior_beta=2.0,
        draws=5000, seed=42,
    )
    assert out["post_control"]["alpha"] == pytest.approx(2 + 100)
    assert out["post_control"]["beta"] == pytest.approx(2 + 900)
    assert out["post_treatment"]["alpha"] == pytest.approx(2 + 120)
    assert out["post_treatment"]["beta"] == pytest.approx(2 + 880)


def test_deterministic_given_seed():
    a = beta_binomial_posterior(1000, 100, 1000, 120, draws=5000, seed=42)
    b = beta_binomial_posterior(1000, 100, 1000, 120, draws=5000, seed=42)
    assert a["prob_treatment_better"] == b["prob_treatment_better"]
    assert a["expected_loss_choose_treatment"] == b["expected_loss_choose_treatment"]


def test_expected_loss_low_when_clearly_better():
    """If treatment is clearly better, the loss from choosing it should be ~0."""
    out = beta_binomial_posterior(
        control_n=5000, control_conversions=250,
        treatment_n=5000, treatment_conversions=400,
        draws=20_000, seed=42,
    )
    assert out["expected_loss_choose_treatment"] < 0.001


def test_credible_interval_brackets_median():
    out = beta_binomial_posterior(5000, 250, 5000, 300, draws=20_000, seed=42)
    lo, hi = out["relative_lift_ci_95"]
    assert lo <= out["relative_lift_median"] <= hi


def test_invalid_inputs_raise():
    with pytest.raises(ValueError):
        beta_binomial_posterior(0, 0, 100, 10)
    with pytest.raises(ValueError):
        beta_binomial_posterior(100, 0, 100, 0, prior_alpha=-1)
    with pytest.raises(ValueError):
        beta_binomial_posterior(100, 0, 100, 0, draws=50)
