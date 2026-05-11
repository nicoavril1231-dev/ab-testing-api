"""Pydantic schemas for the A/B testing API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Sides = Literal["two-sided", "one-sided"]


class HealthResponse(BaseModel):
    status: Literal["ok"]
    version: str


# ─── Sample size ────────────────────────────────────────────────────────── #
class SampleSizeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    baseline: float = Field(..., gt=0, lt=1, description="Current conversion rate p₀.")
    mde: float = Field(..., description="Minimum detectable effect, relative lift (e.g. 0.10 = 10%).")
    alpha: float = Field(0.05, gt=0, lt=1)
    power: float = Field(0.80, gt=0, lt=1)
    sides: Sides = "two-sided"


class SampleSizeResponse(BaseModel):
    n_per_arm: int
    n_total: int
    p0: float
    p1: float
    absolute_lift: float


# ─── Power curve ────────────────────────────────────────────────────────── #
class PowerCurveRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    baseline: float = Field(..., gt=0, lt=1)
    mde: float
    n_min: int = Field(..., ge=1)
    n_max: int = Field(..., ge=1, le=1_000_000)
    n_steps: int = Field(30, ge=2, le=200)
    alpha: float = Field(0.05, gt=0, lt=1)
    sides: Sides = "two-sided"


class PowerCurvePoint(BaseModel):
    n_per_arm: int
    power: float


class PowerCurveResponse(BaseModel):
    points: list[PowerCurvePoint]


# ─── Frequentist analyze ────────────────────────────────────────────────── #
class FrequentistRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    control_n: int = Field(..., gt=0)
    control_conversions: int = Field(..., ge=0)
    treatment_n: int = Field(..., gt=0)
    treatment_conversions: int = Field(..., ge=0)
    alpha: float = Field(0.05, gt=0, lt=1)
    sides: Sides = "two-sided"


class FrequentistResponse(BaseModel):
    p_control: float
    p_treatment: float
    absolute_lift: float
    relative_lift: float
    z: float
    p_value: float
    ci_lower: float
    ci_upper: float
    alpha: float
    sides: Sides
    significant: bool


# ─── Bayesian analyze ───────────────────────────────────────────────────── #
class BayesianRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    control_n: int = Field(..., gt=0)
    control_conversions: int = Field(..., ge=0)
    treatment_n: int = Field(..., gt=0)
    treatment_conversions: int = Field(..., ge=0)
    prior_alpha: float = Field(1.0, gt=0)
    prior_beta: float = Field(1.0, gt=0)
    draws: int = Field(20_000, ge=100, le=200_000)
    seed: int = 42


class PosteriorSummary(BaseModel):
    alpha: float
    beta: float
    mean: float
    std: float


class BayesianResponse(BaseModel):
    post_control: PosteriorSummary
    post_treatment: PosteriorSummary
    prob_treatment_better: float
    expected_loss_choose_treatment: float
    expected_loss_choose_control: float
    relative_lift_median: float
    relative_lift_ci_95: list[float]
    draws: int
    seed: int


# ─── Sequential ─────────────────────────────────────────────────────────── #
class SequentialRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    n_looks: int = Field(..., ge=1, le=10)
    alpha: float = Field(0.05, gt=0, lt=1)
    n_sims: int = Field(5000, ge=100, le=100_000)
    seed: int = 42


class SequentialResponse(BaseModel):
    n_looks: int
    alpha_nominal: float
    alpha_inflated: float
    naive_boundary: float
    pocock_boundary: float
    obf_boundaries: list[float]
    sample_trajectories: list[list[float]]
    n_sims: int
    seed: int
