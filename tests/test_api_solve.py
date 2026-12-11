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


# ── Noise: the real noisy simulation and error mitigation ────────────────────

NO_NOISE = {"p1": 0.0, "p2": 0.0, "readout": 0.0}
GATE_NOISE = {"p1": 0.005, "p2": 0.05, "readout": 0.0}
READOUT_ONLY = {"p1": 0.0, "p2": 0.0, "r01": 0.02, "r10": 0.08, "readout": 0.0}
MIXED_NOISE = {"p1": 0.005, "p2": 0.05, "r01": 0.02, "r10": 0.05, "readout": 0.0}


def noise_of(graph: dict, **settings) -> dict:
    return solve(graph, backend="numpy", restarts=2, **settings)["qaoa"]["noise"]


def test_zero_noise_gives_the_ideal_result():
    noise = noise_of(K4, noise=NO_NOISE)
    assert noise["noisy"]["expected_cut"] == pytest.approx(noise["ideal"]["expected_cut"], abs=1e-9)


def test_gate_noise_lowers_the_result():
    noise = noise_of(FIVE_NODE, noise=GATE_NOISE)
    assert noise["noisy"]["expected_cut"] < noise["ideal"]["expected_cut"]
    for point in (noise["ideal"], noise["noisy"]):
        assert sum(point["probabilities"].values()) == pytest.approx(1.0)
        assert 0.0 <= point["p_optimal"] <= 1.0


def test_readout_fix_exactly_undoes_readout_error():
    noise = noise_of(FIVE_NODE, noise={**READOUT_ONLY, "train_on": "ideal"}, mitigation={"readout": True})
    fixed = noise["mitigated"][0]
    assert fixed["name"] == "readout"
    assert noise["noisy"]["expected_cut"] < noise["ideal"]["expected_cut"]
    assert fixed["expected_cut"] == pytest.approx(noise["ideal"]["expected_cut"], abs=1e-9)
    for bits, prob in noise["ideal"]["probabilities"].items():
        assert fixed["probabilities"][bits] == pytest.approx(prob, abs=1e-9)


def test_zne_moves_the_result_back_towards_ideal():
    noise = noise_of(FIVE_NODE, noise=GATE_NOISE, mitigation={"zne": True})
    zne = noise["mitigated"][0]
    ideal, noisy = noise["ideal"]["expected_cut"], noise["noisy"]["expected_cut"]
    assert zne["name"] == "zne"
    assert abs(zne["expected_cut"] - ideal) < abs(noisy - ideal)
    detail = zne["zne"]
    assert detail["factors"] == [1, 3, 5] and detail["method"] == "richardson"
    assert detail["values"][0] == pytest.approx(noisy)              # noise x1 is the plain noisy run
    assert detail["values"] == sorted(detail["values"], reverse=True)  # more noise, lower cut


def test_readout_fix_and_zne_together_beat_either_alone():
    noise = noise_of(FIVE_NODE, noise=MIXED_NOISE, mitigation={"readout": True, "zne": True})
    ideal = noise["ideal"]["expected_cut"]
    gap = {m["name"]: abs(m["expected_cut"] - ideal) for m in noise["mitigated"]}
    assert list(gap) == ["readout", "zne", "readout+zne"]
    assert gap["readout+zne"] < min(gap["readout"], gap["zne"])


def test_cvar_scores_the_best_part_of_the_results():
    full = noise_of(K4, noise=GATE_NOISE, objective={"type": "cvar", "alpha": 1.0})
    assert full["cvar"]["value"] == pytest.approx(full["noisy"]["expected_cut"])  # alpha 1 = plain average
    top = noise_of(K4, noise=GATE_NOISE, objective={"type": "cvar", "alpha": 0.25})
    assert top["cvar"]["value"] > top["noisy"]["expected_cut"]
    assert top["cvar"]["value"] <= 4.0 + 1e-9


def test_shots_give_a_best_of_shots_cut():
    with_shots = noise_of(K4, noise={**GATE_NOISE, "shots": 1000})
    assert with_shots["noisy"]["best_of_shots"] == 4.0
    assert noise_of(K4, noise=GATE_NOISE)["noisy"].get("best_of_shots") is None


def test_noise_summary_fields():
    noise = noise_of(K4, p=2, noise=GATE_NOISE)
    assert noise["random_guess_ratio"] == pytest.approx(0.75)        # 6 edges / 2 out of max cut 4
    assert noise["gate_counts"] == {"h": 4, "rx": 8, "rzz": 12, "cnot_equivalent": 24}
    assert noise["model"]["p2"] == 0.05 and noise["model"]["train_on"] == "noisy"  # defaults echoed too
    assert noise.get("cvar") is None                                 # null when not asked for


def test_noise_settings_are_checked_for_large_graphs():
    nine_nodes = {"nodes": list(range(9)), "edges": [[i, i + 1] for i in range(8)]}
    response = client.post("/api/solve", json={**nine_nodes, "noise": GATE_NOISE})
    assert response.status_code == 422
    assert "n ≤ 8" in str(response.json()["detail"])


# ── /api/noise-sweep: the real sweep ─────────────────────────────────────────

def sweep(graph: dict, kind: str, values: list, noise: dict, **settings) -> dict:
    response = client.post("/api/noise-sweep", json={**graph, "restarts": 2, "noise": noise,
                                                     "sweep": {"kind": kind, "values": values}, **settings})
    assert response.status_code == 200, response.text
    return response.json()


def test_sweep_over_p2_loses_more_as_noise_grows():
    points = sweep(FIVE_NODE, "p2", [0.1, 0.0, 0.05], {**GATE_NOISE, "p1": 0.0})["points"]
    assert [pt["x"] for pt in points] == [0.0, 0.05, 0.1]                     # sorted
    assert points[0]["noisy"] == pytest.approx(points[0]["ideal"], abs=1e-9)  # no noise at all at p2 = 0
    noisy = [pt["noisy"] for pt in points]
    assert noisy == sorted(noisy, reverse=True)


def test_sweep_over_depth_without_noise_gets_better_with_depth():
    body = sweep(K4, "p", [1, 2], NO_NOISE)
    first, second = body["points"]
    assert first["ideal"] == pytest.approx(3.6975 / 4, abs=1e-3)              # same as /api/solve at p = 1
    assert second["ideal"] == pytest.approx(1.0, abs=1e-3)                     # p = 2 solves K4
    assert body["random_guess_ratio"] == pytest.approx(0.75)


def test_sweep_readout_fix_matches_ideal_at_every_point():
    points = sweep(FIVE_NODE, "p2", [0.0], {**READOUT_ONLY, "train_on": "ideal"},
                   mitigation={"readout": True})["points"]
    for pt in points:
        assert pt["readout"] == pytest.approx(pt["ideal"], abs=1e-9)
        assert pt["zne"] is None and pt["readout_zne"] is None                 # not asked for


def test_sweep_mitigation_moves_results_back_towards_ideal():
    points = sweep(FIVE_NODE, "p2", [0.05, 0.1], MIXED_NOISE,
                   mitigation={"readout": True, "zne": True})["points"]
    for pt in points:
        loss = pt["ideal"] - pt["noisy"]
        assert abs(pt["ideal"] - pt["readout_zne"]) < loss


def test_sweep_answers_503_when_every_slot_is_busy():
    with ExitStack() as hold:
        for _ in range(limits.MAX_CONCURRENT_SOLVES):
            hold.enter_context(limits.solve_slot())
        response = client.post("/api/noise-sweep", json={**K4, "noise": GATE_NOISE,
                                                          "sweep": {"kind": "p", "values": [1]}})
    assert response.status_code == 503
