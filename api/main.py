"""FastAPI service — stateless A/B testing primitives.

Endpoints:
    GET  /                                → banner
    GET  /health                          → liveness probe
    POST /sample-size                     → required n per arm + derived stats
    POST /power-curve                     → (n, power) points for a power curve
    POST /analyze/frequentist             → two-proportion z-test + CI
    POST /analyze/bayesian                → Beta-Binomial posterior, P(B>A), expected loss
    POST /sequential/simulate             → inflated α + Pocock/OBF boundaries
    GET  /docs                            → Swagger UI

Run locally:
    uvicorn api.main:app --reload --port 8000
"""

from __future__ import annotations

import logging

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from ab_testing import __version__
from ab_testing.bayesian import beta_binomial_posterior
from ab_testing.frequentist import two_proportion_z_test
from ab_testing.sample_size import power_curve, required_sample_size
from ab_testing.sequential import simulate_inflated_alpha
from api.schemas import (
    BayesianRequest,
    BayesianResponse,
    FrequentistRequest,
    FrequentistResponse,
    HealthResponse,
    PowerCurveRequest,
    PowerCurveResponse,
    SampleSizeRequest,
    SampleSizeResponse,
    SequentialRequest,
    SequentialResponse,
)

logger = logging.getLogger("ab_testing.api")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


app = FastAPI(
    title="A/B Testing API",
    description=(
        "Stateless A/B testing service: sample size calculator, frequentist analyzer, "
        "Bayesian (Beta-Binomial) posterior, sequential boundaries (Pocock & O'Brien-Fleming). "
        "Companion to nicoavril1231-dev/SiteWeb — same formulas, same numbers."
    ),
    version=__version__,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.get("/", include_in_schema=False)
async def root() -> dict[str, str]:
    return {
        "service": "ab-testing-api",
        "version": __version__,
        "docs": "/docs",
        "endpoints": (
            "POST /sample-size, POST /power-curve, "
            "POST /analyze/frequentist, POST /analyze/bayesian, "
            "POST /sequential/simulate"
        ),
    }


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    return HealthResponse(status="ok", version=__version__)


@app.post("/sample-size", response_model=SampleSizeResponse)
async def sample_size_endpoint(req: SampleSizeRequest) -> SampleSizeResponse:
    try:
        out = required_sample_size(
            baseline=req.baseline,
            mde=req.mde,
            alpha=req.alpha,
            power=req.power,
            sides=req.sides,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return SampleSizeResponse(**out)


@app.post("/power-curve", response_model=PowerCurveResponse)
async def power_curve_endpoint(req: PowerCurveRequest) -> PowerCurveResponse:
    if req.n_max < req.n_min:
        raise HTTPException(status_code=422, detail="n_max must be >= n_min")
    try:
        points = power_curve(
            baseline=req.baseline,
            mde=req.mde,
            n_min=req.n_min,
            n_max=req.n_max,
            n_steps=req.n_steps,
            alpha=req.alpha,
            sides=req.sides,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return PowerCurveResponse(points=points)


@app.post("/analyze/frequentist", response_model=FrequentistResponse)
async def analyze_frequentist(req: FrequentistRequest) -> FrequentistResponse:
    try:
        out = two_proportion_z_test(
            control_n=req.control_n,
            control_conversions=req.control_conversions,
            treatment_n=req.treatment_n,
            treatment_conversions=req.treatment_conversions,
            alpha=req.alpha,
            sides=req.sides,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return FrequentistResponse(**out)


@app.post("/analyze/bayesian", response_model=BayesianResponse)
async def analyze_bayesian(req: BayesianRequest) -> BayesianResponse:
    try:
        out = beta_binomial_posterior(
            control_n=req.control_n,
            control_conversions=req.control_conversions,
            treatment_n=req.treatment_n,
            treatment_conversions=req.treatment_conversions,
            prior_alpha=req.prior_alpha,
            prior_beta=req.prior_beta,
            draws=req.draws,
            seed=req.seed,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return BayesianResponse(**out)


@app.post("/sequential/simulate", response_model=SequentialResponse)
async def sequential_endpoint(req: SequentialRequest) -> SequentialResponse:
    try:
        out = simulate_inflated_alpha(
            n_looks=req.n_looks,
            alpha=req.alpha,
            n_sims=req.n_sims,
            seed=req.seed,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return SequentialResponse(**out)
