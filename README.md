# A/B Testing API

[![CI](https://github.com/nicoavril1231-dev/ab-testing-api/actions/workflows/ci.yml/badge.svg)](https://github.com/nicoavril1231-dev/ab-testing-api/actions/workflows/ci.yml)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/release/python-3110/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Stateless A/B testing primitives — **sample size**, **frequentist analysis**,
**Bayesian (Beta-Binomial)** posteriors, **sequential boundaries** (Pocock &
O'Brien-Fleming), and power curves. FastAPI service with the same formulas
as the interactive demo in the [companion portfolio site](https://github.com/nicoavril1231-dev/SiteWeb).

Live: `https://ab-testing-api.onrender.com/docs` (set after first Render deploy)

---

## Endpoints

| Method | Path | Description |
| --- | --- | --- |
| GET | `/health` | Liveness probe. |
| POST | `/sample-size` | Required `n` per arm + derived stats. |
| POST | `/power-curve` | Power as a function of sample size. |
| POST | `/analyze/frequentist` | Two-proportion z-test + CI. |
| POST | `/analyze/bayesian` | Beta-Binomial posterior, P(B > A), expected loss. |
| POST | `/sequential/simulate` | Inflated α + Pocock / OBF boundaries. |
| GET | `/docs` | Swagger UI. |

### Quick example

```bash
curl -s -X POST https://ab-testing-api.onrender.com/sample-size \
  -H 'Content-Type: application/json' \
  -d '{"baseline":0.05,"mde":0.10,"alpha":0.05,"power":0.80}'
```

```json
{
  "n_per_arm": 31243,
  "n_total": 62486,
  "p0": 0.05,
  "p1": 0.055,
  "absolute_lift": 0.005
}
```

---

## Why this exists

Most A/B testing libraries make you choose between Python-friendly (statsmodels,
scipy) and product-friendly (web calculators, vendor SDKs). This API gives you
the calculator-friendly surface area on top of textbook-correct math:

- **Pooled-variance two-proportion z-test** for the test statistic; **unpooled**
  for the CI — the standard convention used by NIST and statsmodels.
- **Beta-Binomial conjugate update** for Bayesian; expected loss is computed
  via Monte Carlo against a seeded RNG so the same payload returns the same
  numbers every call.
- **Pocock & O'Brien-Fleming boundaries** tabulated from Jennison & Turnbull,
  *Group Sequential Methods* (2000).
- **Simulator** for inflated Type I error under naïve peeking — the single
  most expensive mistake teams make running tests.

---

## Quickstart (local)

```bash
git clone https://github.com/nicoavril1231-dev/ab-testing-api.git
cd ab-testing-api
uv venv && source .venv/bin/activate    # or .venv\Scripts\activate on Windows
uv pip install -e ".[dev]"

uvicorn api.main:app --reload --port 8000
# → http://localhost:8000/docs

pytest
```

### Docker

```bash
docker build -t ab-testing-api .
docker run --rm -p 8000:8000 ab-testing-api
```

---

## Deploy to Render

1. Fork or push this repo to GitHub.
2. Render → **New** → **Blueprint** → connect this repo.
3. Render reads [`render.yaml`](./render.yaml), builds the Dockerfile, exposes
   the service. Free plan, Frankfurt region, auto-deploy on push.

The free dyno sleeps after 15 min of inactivity. First request after a sleep
takes ~30 s; subsequent requests are sub-second.

---

## Stack

- **Python 3.11**, `numpy`, `scipy`
- **FastAPI** + `uvicorn` + `pydantic` v2
- **pytest** + `httpx` + `ruff`
- **Docker** multi-stage (~350 MB final)
- **GitHub Actions** — ruff → pytest+coverage → Docker build + smoke test

---

## Project layout

```
.
├── api/                       FastAPI app
│   ├── main.py                Routes
│   └── schemas.py             Pydantic request/response models
├── src/ab_testing/            Pure library (no FastAPI dependency)
│   ├── sample_size.py
│   ├── frequentist.py
│   ├── bayesian.py
│   └── sequential.py
├── tests/                     pytest suite (~30 tests, textbook anchored)
├── Dockerfile                 Multi-stage build
├── render.yaml                Render Blueprint
└── .github/workflows/ci.yml   CI: lint + test + docker build
```

---

## License

MIT — see [LICENSE](./LICENSE).
