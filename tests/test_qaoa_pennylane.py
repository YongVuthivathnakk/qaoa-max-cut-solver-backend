"""Cross-checks: the PennyLane solver (solvers/qaoa_pennylane.py) must agree with NumPy and Qiskit Aer."""
import numpy as np
import pytest

from solvers.graph_utils import compute_costs
from solvers.qaoa_pennylane import build_probs_fn, qaoa_probs_pennylane, run_qaoa_pennylane
from solvers.qaoa_solver import qaoa_state, run_qaoa
from tests.test_qaoa_qiskit import aer_probs

K4 = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
CYCLE4 = [(0, 1), (1, 2), (2, 3), (3, 0)]
FIVE_NODE = [(0, 1), (0, 4), (1, 2), (1, 3), (2, 3), (3, 4)]  # uneven graph: catches node mix-ups
GRAPHS = {"K4": (4, K4), "cycle4": (4, CYCLE4), "five_node": (5, FIVE_NODE)}


def numpy_probs(n, edges, params, p):
    return np.abs(qaoa_state(params, p, compute_costs(n, edges))) ** 2


# ── Same angles, same probabilities ──────────────────────────────────────────

@pytest.mark.parametrize("graph", GRAPHS)
@pytest.mark.parametrize("p", [1, 2, 3])
def test_pennylane_matches_numpy_for_the_same_angles(graph, p):
    n, edges = GRAPHS[graph]
    params = np.random.default_rng(p).uniform(0, np.pi, 2 * p)
    assert np.allclose(qaoa_probs_pennylane(params, p, n, edges), numpy_probs(n, edges, params, p), atol=1e-10)


@pytest.mark.parametrize("graph", GRAPHS)
def test_all_three_simulators_agree(graph):
    n, edges = GRAPHS[graph]
    params = np.array([0.7, 0.2, 0.4, 0.9])  # p=2
    pennylane = qaoa_probs_pennylane(params, 2, n, edges)
    assert np.allclose(pennylane, numpy_probs(n, edges, params, 2), atol=1e-10)
    assert np.allclose(pennylane, aer_probs(edges, params, 2, n=n), atol=1e-10)


def test_pennylane_and_numpy_agree_on_bit_order():
    # One edge (0,1) on 3 nodes: reversing the bit order would swap node 0 with node 2 and break this.
    params = np.array([0.9, 0.4])
    assert np.allclose(qaoa_probs_pennylane(params, 1, 3, [(0, 1)]),
                       numpy_probs(3, [(0, 1)], params, 1), atol=1e-10)


# ── Basic properties ─────────────────────────────────────────────────────────

def test_probabilities_are_valid():
    probs = qaoa_probs_pennylane(np.array([0.5, 0.3]), 1, 5, FIVE_NODE)
    assert probs.shape == (32,)
    assert np.isclose(probs.sum(), 1.0) and probs.min() >= 0


def test_zero_angles_give_uniform_distribution():
    assert np.allclose(qaoa_probs_pennylane(np.zeros(2), 1, 4, K4), 1 / 16)


def test_built_circuit_can_be_reused():
    # The optimizer calls the same circuit many times with new angles.
    probs_fn = build_probs_fn(4, K4, 1)
    for params in ([0.1, 0.2], [0.5, 0.3], [1.0, 0.7]):
        assert np.allclose(probs_fn(np.array(params)), numpy_probs(4, K4, np.array(params), 1), atol=1e-10)


# ── Full solver (COBYLA with restarts) ───────────────────────────────────────

@pytest.fixture(scope="module")
def k4_pennylane():
    return run_qaoa_pennylane(4, K4, p=1, restarts=3, seed=0)


def test_solver_returns_the_numpy_keys_plus_backend(k4_pennylane):
    numpy_keys = {"p", "params", "exp_cut", "ratio", "probs", "evals", "time"}
    assert set(k4_pennylane) == numpy_keys | {"backend"}
    assert k4_pennylane["backend"] == "pennylane"
    assert len(k4_pennylane["params"]) == 2 and len(k4_pennylane["probs"]) == 16


def test_k4_result_is_valid(k4_pennylane):
    assert len(K4) / 2 < k4_pennylane["exp_cut"] <= 4  # better than a random cut, never above the max
    assert 0 < k4_pennylane["ratio"] <= 1
    assert np.isclose(k4_pennylane["probs"].sum(), 1.0)


def test_solver_reaches_the_same_cut_as_numpy(k4_pennylane):
    numpy_result = run_qaoa(4, K4, p=1, restarts=3, seed=0)
    assert k4_pennylane["exp_cut"] == pytest.approx(numpy_result["exp_cut"], abs=1e-6)


def test_cycle4_p1_reaches_known_optimum():
    # For a triangle-free 2-regular graph, the best p=1 QAOA expectation is 0.75 per edge.
    result = run_qaoa_pennylane(4, CYCLE4, p=1, restarts=5, seed=0)
    assert result["exp_cut"] == pytest.approx(3.0, abs=1e-3)


def test_same_seed_gives_the_same_result(k4_pennylane):
    again = run_qaoa_pennylane(4, K4, p=1, restarts=3, seed=0)
    assert again["exp_cut"] == k4_pennylane["exp_cut"]
    assert np.array_equal(again["params"], k4_pennylane["params"])


def test_deadline_stops_the_pennylane_solver():
    class Expired(Exception):
        pass

    class ExpiredDeadline:
        def check(self):
            raise Expired

    with pytest.raises(Expired):
        run_qaoa_pennylane(4, K4, p=1, restarts=2, deadline=ExpiredDeadline())
