"""End-to-end API tests via FastAPI's TestClient."""

from __future__ import annotations


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_root(client):
    r = client.get("/")
    assert r.status_code == 200
    assert r.json()["service"] == "ab-testing-api"


def test_sample_size(client):
    r = client.post("/sample-size", json={
        "baseline": 0.05, "mde": 0.10, "alpha": 0.05, "power": 0.80, "sides": "two-sided",
    })
    assert r.status_code == 200, r.text
    body = r.json()
    assert 29_000 < body["n_per_arm"] < 33_000
    assert body["n_total"] == 2 * body["n_per_arm"]
    assert body["p1"] > body["p0"]


def test_sample_size_invalid_baseline_returns_422(client):
    r = client.post("/sample-size", json={"baseline": 1.5, "mde": 0.10})
    assert r.status_code == 422


def test_power_curve_shape(client):
    r = client.post("/power-curve", json={
        "baseline": 0.10, "mde": 0.20, "n_min": 100, "n_max": 5000, "n_steps": 10,
    })
    assert r.status_code == 200, r.text
    pts = r.json()["points"]
    assert len(pts) >= 8
    powers = [p["power"] for p in pts]
    # Monotonically non-decreasing
    for a, b in zip(powers, powers[1:], strict=False):
        assert b + 1e-9 >= a


def test_analyze_frequentist(client):
    r = client.post("/analyze/frequentist", json={
        "control_n": 8000, "control_conversions": 400,
        "treatment_n": 8000, "treatment_conversions": 480,
    })
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["significant"] is True
    assert body["p_value"] < 0.05


def test_analyze_frequentist_invalid_conversions(client):
    r = client.post("/analyze/frequentist", json={
        "control_n": 100, "control_conversions": 200,  # > n
        "treatment_n": 100, "treatment_conversions": 50,
    })
    assert r.status_code == 422


def test_analyze_bayesian(client):
    r = client.post("/analyze/bayesian", json={
        "control_n": 5000, "control_conversions": 250,
        "treatment_n": 5000, "treatment_conversions": 350,
        "draws": 5000, "seed": 42,
    })
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["prob_treatment_better"] > 0.99
    assert body["post_control"]["alpha"] == 1 + 250  # default prior
    assert body["post_treatment"]["alpha"] == 1 + 350


def test_sequential_simulate(client):
    r = client.post("/sequential/simulate", json={
        "n_looks": 5, "alpha": 0.05, "n_sims": 2000, "seed": 42,
    })
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["alpha_inflated"] > 0.05  # peeking inflates
    assert len(body["obf_boundaries"]) == 5
    assert body["pocock_boundary"] > 1.96


def test_sequential_n_looks_out_of_range(client):
    r = client.post("/sequential/simulate", json={"n_looks": 50, "alpha": 0.05})
    assert r.status_code == 422
