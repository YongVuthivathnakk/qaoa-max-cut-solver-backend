"""/api/solve with the real solvers: the answers must be right, not only the right shape."""
import re
from contextlib import ExitStack

import pytest
from fastapi.testclient import TestClient

import limits
from main import app
from solvers.graph_utils import compute_costs

client = TestClient(app)

K4 = {"nodes": [0, 1, 2, 3], "edges": [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]]}
CYCLE4 = {"nodes": [0, 1, 2, 3], "edges": [[0, 1], [1, 2], [2, 3], [3, 0]]}
FIVE_NODE = {"nodes": [0, 1, 2, 3, 4], "edges": [[0, 1], [0, 4], [1, 2], [1, 3], [2, 3], [3, 4]]}
BACKENDS = ["qiskit_aer", "pennylane", "numpy"]
ALL_CLASSICAL = ["brute_force", "greedy", "local_search", "random_sampling", "goemans_williamson"]


def solve(graph: dict, **settings) -> dict:
    response = client.post("/api/solve", json={**graph, "restarts": 3, **settings})
    assert response.status_code == 200, response.text
    return response.json()


def cut_of(bitstring: str, graph: dict) -> float:
    """Cut value of a bitstring (node 0 is the rightmost bit)."""
    costs = compute_costs(len(graph["nodes"]), [tuple(e) for e in graph["edges"]])
    return float(costs[int(bitstring, 2)])


# ── QAOA: right answers on every simulator ───────────────────────────────────

@pytest.mark.parametrize("backend", BACKENDS)
def test_k4_depth_1_reaches_the_known_expected_cut(backend):
    qaoa = solve(K4, backend=backend)["qaoa"]
    assert qaoa["expected_cut"] == pytest.approx(3.6975, abs=1e-4)
    assert qaoa["approximation_ratio"] == pytest.approx(3.6975 / 4, abs=1e-4)


@pytest.mark.parametrize("backend", BACKENDS)
def test_expected_cut_matches_the_probabilities(backend):
    qaoa = solve(FIVE_NODE, backend=backend)["qaoa"]
    from_probs = sum(prob * cut_of(bits, FIVE_NODE) for bits, prob in qaoa["probabilities"].items())
    assert sum(qaoa["probabilities"].values()) == pytest.approx(1.0)
    assert qaoa["expected_cut"] == pytest.approx(from_probs, abs=1e-6)


def test_all_three_simulators_give_the_same_answer():
    # The optimizer stops at very slightly different angles on each simulator (about 1e-4 apart), so the
    # probabilities match to 1e-3 here; for identical angles they match to 1e-10 (tests/test_qaoa_pennylane.py)
    results = [solve(FIVE_NODE, backend=backend)["qaoa"] for backend in BACKENDS]
    first = results[0]
    for other in results[1:]:
        assert other["expected_cut"] == pytest.approx(first["expected_cut"], abs=1e-6)
        for bits, prob in first["probabilities"].items():
            assert other["probabilities"][bits] == pytest.approx(prob, abs=1e-3)


def test_cycle4_depth_1_reaches_3_and_lists_both_best_cuts():
    qaoa = solve(CYCLE4, backend="numpy")["qaoa"]
    assert qaoa["expected_cut"] == pytest.approx(3.0, abs=1e-4)
    assert qaoa["optimal_bitstrings"] == ["0101", "1010"]


def test_k4_depth_2_finds_the_max_cut_every_time():
    qaoa = solve(K4, backend="numpy", p=2)["qaoa"]
    assert qaoa["approximation_ratio"] == pytest.approx(1.0, abs=1e-4)


def test_same_request_gives_the_same_answer():
    first, second = solve(K4, backend="pennylane"), solve(K4, backend="pennylane")
    for key in ("expected_cut", "params", "probabilities", "evaluations"):
        assert first["qaoa"][key] == second["qaoa"][key]


def test_isolated_node_is_allowed():
    body = solve({"nodes": [0, 1, 2], "edges": [[0, 1]]}, backend="numpy")
    assert body["graph"]["max_cut"] == 1.0
    assert body["qaoa"]["expected_cut"] == pytest.approx(1.0, abs=1e-4)


# ── Qiskit Aer extras: real shots and the real circuit ───────────────────────

def test_aer_counts_add_up_and_follow_the_probabilities():
    qaoa = solve(K4, backend="qiskit_aer", shots=4000)["qaoa"]
    assert qaoa["shots"] == 4000
    assert sum(qaoa["counts"].values()) == 4000
    for bits, count in qaoa["counts"].items():
        assert len(bits) == 4
        assert count / 4000 == pytest.approx(qaoa["probabilities"][bits], abs=0.04)


def test_aer_circuit_uses_the_returned_angles():
    qaoa = solve(CYCLE4, backend="qiskit_aer", p=2)["qaoa"]
    qasm = qaoa["circuit_qasm"]
    rzz_angles = [float(a) for a in re.findall(r"rzz\(([^)]+)\)", qasm)]
    rx_angles = [float(a) for a in re.findall(r"rx\(([^)]+)\)", qasm)]
    assert qasm.count("h q[") == 4
    assert len(rzz_angles) == 4 * 2 and len(rx_angles) == 4 * 2      # edges x p, nodes x p
    for layer, (gamma, beta) in enumerate(zip(qaoa["params"]["gamma"], qaoa["params"]["beta"])):
        assert rzz_angles[4 * layer:4 * layer + 4] == pytest.approx([-gamma] * 4)
        assert rx_angles[4 * layer:4 * layer + 4] == pytest.approx([2 * beta] * 4)


# ── Classical baselines ──────────────────────────────────────────────────────

def test_every_classical_result_is_a_real_cut():
    body = solve(FIVE_NODE, algorithms=ALL_CLASSICAL)
    assert body["qaoa"] is None
    assert set(body["classical"]) == set(ALL_CLASSICAL)
    for algorithm, result in body["classical"].items():
        assert cut_of(result["bitstring"], FIVE_NODE) == result["cut"], algorithm
        assert result["ratio"] == pytest.approx(result["cut"] / body["graph"]["max_cut"]), algorithm
        assert result["cut"] <= body["graph"]["max_cut"], algorithm


def test_brute_force_checks_every_cut():
    result = solve(FIVE_NODE, algorithms=["brute_force"])["classical"]["brute_force"]
    assert result["cut"] == 5.0 and result["evaluations"] == 2 ** 5


# ── Limits: busy (503) and too slow (504) ────────────────────────────────────

def test_solve_answers_503_when_every_slot_is_busy():
    with ExitStack() as hold:
        for _ in range(limits.MAX_CONCURRENT_SOLVES):
            hold.enter_context(limits.solve_slot())
        response = client.post("/api/solve", json=K4)
    assert response.status_code == 503
    assert response.headers["Retry-After"] == "5"


def test_solve_answers_504_when_it_passes_the_time_limit(monkeypatch):
    monkeypatch.setattr(limits, "TIME_LIMIT_SECONDS", -1.0)  # already over the limit
    response = client.post("/api/solve", json={**K4, "backend": "numpy"})
    assert response.status_code == 504
    assert "time limit" in response.json()["detail"]
