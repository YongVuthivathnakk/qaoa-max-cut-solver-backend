"""API tests: send real HTTP requests to the app, the way the frontend will."""
import numpy as np
import pytest
from fastapi.testclient import TestClient

from main import app
from models.response import SolveResponse, SweepResponse

client = TestClient(app)

K4 = {"nodes": [0, 1, 2, 3], "edges": [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]]}
NOISE = {"p1": 0.01, "p2": 0.02, "readout": 0.02}


def post_solve(**overrides):
    return client.post("/api/solve", json={**K4, **overrides})


# ── /api/health ──────────────────────────────────────────────────────────────

def test_health():
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


# ── /api/solve ───────────────────────────────────────────────────────────────

def test_solve_default_request():
    response = post_solve()
    assert response.status_code == 200
    body = response.json()
    SolveResponse.model_validate(body)                                    # matches the contract
    assert body["graph"]["max_cut"] == 4.0
    assert len(body["qaoa"]["probabilities"]) == 16
    assert sum(body["qaoa"]["probabilities"].values()) == pytest.approx(1.0)
    assert "noise" not in body["qaoa"]                                    # noise off: key left out
    assert set(body["classical"]) == {"brute_force", "greedy", "local_search"}  # default algorithms


def test_solve_on_qiskit_aer_returns_shots_and_counts():
    qaoa = post_solve(backend="qiskit_aer", shots=2000).json()["qaoa"]
    assert qaoa["backend"] == "qiskit_aer" and qaoa["shots"] == 2000
    assert sum(qaoa["counts"].values()) == 2000
    assert qaoa["circuit_qasm"].startswith("OPENQASM 2.0")


def test_solve_on_pennylane():
    qaoa = post_solve(backend="pennylane").json()["qaoa"]
    assert qaoa["backend"] == "pennylane"
    assert "counts" not in qaoa


def test_solve_on_numpy_has_no_simulator_extras():
    qaoa = post_solve(backend="numpy").json()["qaoa"]
    assert not {"backend", "shots", "counts", "circuit_qasm"} & set(qaoa)


def test_solve_depth_sets_the_number_of_angles():
    params = post_solve(p=3).json()["qaoa"]["params"]
    assert len(params["gamma"]) == 3 and len(params["beta"]) == 3


def test_solve_with_noise_and_mitigation():
    body = post_solve(noise=NOISE, mitigation={"readout": True, "zne": True},
                      objective={"type": "cvar", "alpha": 0.25}).json()
    SolveResponse.model_validate(body)
    noise = body["qaoa"]["noise"]
    assert noise["noisy"]["expected_cut"] < noise["ideal"]["expected_cut"]  # noise makes it worse
    assert [m["name"] for m in noise["mitigated"]] == ["readout", "zne", "readout+zne"]
    assert noise["cvar"]["alpha"] == 0.25


def test_solve_classical_only():
    body = post_solve(algorithms=["goemans_williamson"]).json()
    assert body["qaoa"] is None
    assert body["classical"]["goemans_williamson"]["ratio"] == 1.0


# ── Bad requests get a 422 with a readable reason ────────────────────────────

@pytest.mark.parametrize("bad, reason", [
    ({"edges": [[0, 9]]}, "not in nodes"),
    ({"edges": [[1, 1]]}, "self-loop"),
    ({"backend": "cirq"}, "backend"),
    ({"p": 7}, "p"),
])
def test_bad_solve_requests_are_rejected(bad, reason):
    response = post_solve(**bad)
    assert response.status_code == 422
    assert reason in str(response.json()["detail"])


def test_old_paths_are_gone():
    assert client.get("/health").status_code == 404
    assert client.post("/solve", json=K4).status_code == 404


# ── /api/noise-sweep ─────────────────────────────────────────────────────────

def test_noise_sweep_over_depth():
    body = client.post("/api/noise-sweep", json={**K4, "noise": NOISE,
                                                 "sweep": {"kind": "p", "values": [3, 1, 2]}}).json()
    SweepResponse.model_validate(body)
    assert [pt["x"] for pt in body["points"]] == [1, 2, 3]                # sorted
    assert body["random_guess_ratio"] == pytest.approx(0.75)


def test_noise_sweep_over_2q_noise_with_mitigation():
    body = client.post("/api/noise-sweep", json={
        **K4, "noise": NOISE, "mitigation": {"readout": True, "zne": True},
        "sweep": {"kind": "p2", "values": [0.0, 0.05, 0.1]},
    }).json()
    noisy = [pt["noisy"] for pt in body["points"]]
    assert noisy == sorted(noisy, reverse=True)                           # more noise, lower ratio
    assert all(pt["zne"] is not None for pt in body["points"])


def test_bad_noise_sweep_is_rejected():
    response = client.post("/api/noise-sweep", json={**K4, "noise": NOISE, "sweep": {"kind": "p", "values": [5]}})
    assert response.status_code == 422


# ── Real solvers: results that made-up data could not produce ────────────────

RING8 = {"nodes": list(range(8)), "edges": [[i, (i + 1) % 8] for i in range(8)]}


@pytest.mark.parametrize("backend", ["numpy", "qiskit_aer", "pennylane"])
def test_solve_reproduces_the_paper_ring_result(backend):
    # Wang et al., PRA 97, 022304 (2018): p=1 QAOA on an even ring reaches ratio 3/4
    qaoa = client.post("/api/solve", json={**RING8, "p": 1, "restarts": 3, "backend": backend}).json()["qaoa"]
    assert qaoa["approximation_ratio"] == pytest.approx(0.75, abs=1e-4)
    assert qaoa["optimal_bitstrings"] == ["01010101", "10101010"]


def test_reported_angles_give_the_reported_expected_cut():
    from solvers.graph_utils import compute_costs
    from solvers.qaoa_solver import expected_cut

    qaoa = post_solve(backend="qiskit_aer", p=2, restarts=3).json()["qaoa"]
    params = np.array(qaoa["params"]["gamma"] + qaoa["params"]["beta"])
    edges = [tuple(e) for e in K4["edges"]]
    assert expected_cut(params, 2, compute_costs(4, edges)) == pytest.approx(qaoa["expected_cut"], abs=1e-6)


def test_classical_results_are_real_cuts():
    body = post_solve(algorithms=["brute_force", "greedy", "local_search", "random_sampling",
                                  "goemans_williamson"]).json()
    assert body["classical"]["brute_force"]["ratio"] == 1.0
    for result in body["classical"].values():
        bits = result["bitstring"][::-1]                                 # node 0 is on the right
        cut = sum(bits[u] != bits[v] for u, v in K4["edges"])
        assert cut == result["cut"] and 0 < result["ratio"] <= 1


def test_zero_noise_trained_on_ideal_matches_the_ideal_run():
    noise = {"p1": 0, "p2": 0, "readout": 0, "train_on": "ideal"}
    noise_result = post_solve(backend="numpy", noise=noise).json()["qaoa"]["noise"]
    assert noise_result["noisy"]["expected_cut"] == pytest.approx(noise_result["ideal"]["expected_cut"], abs=1e-9)


def test_noise_with_shots_samples_like_hardware():
    noise = post_solve(noise={**NOISE, "shots": 1000}).json()["qaoa"]["noise"]
    assert noise["noisy"]["best_of_shots"] == 4.0                       # K4's best cut shows up in 1000 shots
    assert all(abs(prob * 1000 - round(prob * 1000)) < 1e-9 for prob in noise["noisy"]["probabilities"].values())
    assert "best_of_shots" not in noise["ideal"]


def test_noise_sweep_over_depth_follows_the_paper_on_a_ring():
    ring6 = {"nodes": list(range(6)), "edges": [[i, (i + 1) % 6] for i in range(6)]}
    body = client.post("/api/noise-sweep", json={**ring6, "noise": NOISE, "restarts": 5,
                                                 "sweep": {"kind": "p", "values": [1, 2]}}).json()
    ideal = [pt["ideal"] for pt in body["points"]]
    assert ideal == pytest.approx([3 / 4, 5 / 6], abs=1e-3)               # (2p+1)/(2p+2)
    assert all(pt["noisy"] < pt["ideal"] for pt in body["points"])


def test_solve_past_the_time_limit_returns_504(monkeypatch):
    import limits
    monkeypatch.setattr(limits, "TIME_LIMIT_SECONDS", 0.0)
    response = post_solve()
    assert response.status_code == 504
    assert "time limit" in response.json()["detail"]


# ── CORS: which frontends may call the API ───────────────────────────────────

def preflight(app_client, origin):
    return app_client.options("/api/solve", headers={"Origin": origin, "Access-Control-Request-Method": "POST"})


def test_cors_allows_local_frontend_by_default():
    assert preflight(client, "http://localhost:3000").headers["access-control-allow-origin"] == "http://localhost:3000"
    assert "access-control-allow-origin" not in preflight(client, "https://evil.example").headers


def test_cors_origins_come_from_the_environment(monkeypatch):
    import importlib

    import main
    monkeypatch.setenv("ALLOWED_ORIGINS", "https://qaoa-max-cut-solver-frontend.vercel.app/, http://localhost:3000")
    try:
        custom = TestClient(importlib.reload(main).app)
        vercel = "https://qaoa-max-cut-solver-frontend.vercel.app"
        assert preflight(custom, vercel).headers["access-control-allow-origin"] == vercel   # trailing slash ignored
        assert preflight(custom, "http://localhost:3000").status_code == 200
        assert "access-control-allow-origin" not in preflight(custom, "https://other.vercel.app").headers
    finally:
        monkeypatch.undo()
        importlib.reload(main)
