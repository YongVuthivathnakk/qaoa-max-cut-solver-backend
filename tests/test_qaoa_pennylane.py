"""Cross-checks: the PennyLane solver (solvers/qaoa_pennylane.py) must agree with NumPy and Qiskit Aer."""
import numpy as np
import pennylane as qml
import pytest

from solvers.graph_utils import compute_costs
from solvers.noise_model import apply_readout, depolarize_1q, depolarize_2q
from solvers.qaoa_density import measured_probs
from solvers.qaoa_pennylane import (
    build_probs_fn, depolarizing_2q_kraus, measured_probs_pennylane, qaoa_probs_pennylane, readout_kraus,
    run_qaoa_pennylane,
)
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


# ── Noise: each piece matches the NumPy noise model ──────────────────────────

def random_rho(n, seed):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(2 ** n, 2 ** n)) + 1j * rng.normal(size=(2 ** n, 2 ** n))
    rho = a @ a.conj().T
    return rho / np.trace(rho)


def apply_kraus(kraus, rho):
    return sum(K @ rho @ K.conj().T for K in kraus)


@pytest.mark.parametrize("kraus", [depolarizing_2q_kraus(0.3), readout_kraus(0.05, 0.12)], ids=["2q", "readout"])
def test_kraus_sets_are_complete(kraus):
    # sum of K^dag K = I means no probability leaks away.
    assert np.allclose(sum(K.conj().T @ K for K in kraus), np.eye(len(kraus[0])))


def test_pennylane_1q_depolarizing_matches_numpy_after_conversion():
    # Qiskit-style strength p equals PennyLane's DepolarizingChannel(3p/4).
    p1, rho = 0.2, random_rho(1, seed=30)
    kraus = qml.DepolarizingChannel.compute_kraus_matrices(3 * p1 / 4)
    assert np.allclose(apply_kraus(kraus, rho), depolarize_1q(rho, p1, 0, 1))


def test_2q_depolarizing_kraus_matches_numpy():
    p2, rho = 0.3, random_rho(2, seed=31)
    assert np.allclose(apply_kraus(depolarizing_2q_kraus(p2), rho), depolarize_2q(rho, p2, 0, 1, 2))


def test_readout_kraus_matches_numpy():
    probs = np.array([0.7, 0.3])
    out = apply_kraus(readout_kraus(0.05, 0.12), np.diag(probs).astype(complex))
    assert np.allclose(np.real(np.diag(out)), apply_readout(probs, 0.05, 0.12, 1))


# ── Noise: the full noisy circuit matches qaoa_density.measured_probs ────────

NOISE_CASES = {
    "gate_only": (0.01, 0.02, 0.0, 0.0),
    "readout_only": (0.0, 0.0, 0.04, 0.08),
    "weak": (0.01, 0.02, 0.02, 0.03),
    "strong": (0.05, 0.10, 0.05, 0.08),
}


@pytest.mark.parametrize("graph", GRAPHS)
@pytest.mark.parametrize("noise", NOISE_CASES)
def test_noisy_pennylane_matches_numpy_noise_model(graph, noise):
    n, edges = GRAPHS[graph]
    params = np.array([0.7, 0.2, 0.4, 0.9])  # p=2
    pennylane = measured_probs_pennylane(params, 2, n, edges, *NOISE_CASES[noise])
    assert np.allclose(pennylane, measured_probs(params, 2, n, edges, *NOISE_CASES[noise]), atol=1e-10)
    assert np.isclose(pennylane.sum(), 1.0)


@pytest.mark.parametrize("scale", [3, 5])
def test_noisy_pennylane_folding_matches_numpy(scale):
    params = np.array([0.49, 0.28])
    noise = NOISE_CASES["weak"]
    assert np.allclose(measured_probs_pennylane(params, 1, 4, K4, *noise, scale=scale),
                       measured_probs(params, 1, 4, K4, *noise, scale=scale), atol=1e-10)


def test_noisy_circuit_with_zero_noise_matches_noiseless_pennylane():
    params = np.array([0.49, 0.28])
    assert np.allclose(measured_probs_pennylane(params, 1, 4, K4, 0, 0, 0, 0),
                       qaoa_probs_pennylane(params, 1, 4, K4), atol=1e-10)
