"""Cross-checks: the Qiskit Aer solver (solvers/qaoa_qiskit.py) must agree with the NumPy solver."""
import numpy as np
import pytest
from qiskit import transpile
from qiskit_aer import AerSimulator

from solvers.graph_utils import compute_costs
from solvers.qaoa_qiskit import build_qaoa_circuit, run_qaoa_qiskit
from solvers.qaoa_solver import qaoa_state, run_qaoa

K4 = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
CYCLE4 = [(0, 1), (1, 2), (2, 3), (3, 0)]
GRAPHS = {"K4": K4, "cycle4": CYCLE4}


def aer_probs(edges, params, p, n=4):
    """Probabilities from Qiskit Aer for fixed angles (no optimizer, no shots)."""
    qc, gammas, betas = build_qaoa_circuit(n, edges, p, measure=False)
    values = dict(zip(gammas, params[:p])) | dict(zip(betas, params[p:]))
    sim = AerSimulator(method="statevector")
    result = sim.run(transpile(qc.assign_parameters(values), sim)).result()
    return np.asarray(result.data(0)["probabilities"])


# ── Same angles, same probabilities ──────────────────────────────────────────

@pytest.mark.parametrize("graph", GRAPHS)
@pytest.mark.parametrize("p", [1, 2])
def test_aer_matches_numpy_for_the_same_angles(graph, p):
    edges = GRAPHS[graph]
    params = np.random.default_rng(p).uniform(0, np.pi, 2 * p)
    numpy_probs = np.abs(qaoa_state(params, p, compute_costs(4, edges))) ** 2
    assert np.allclose(aer_probs(edges, params, p), numpy_probs, atol=1e-10)


def test_aer_and_numpy_agree_on_bit_order():
    # One edge (0,1) on 3 nodes: only states where node 0 and node 1 differ can gain weight from the cut,
    # so any mix-up of which bit is which node would show up as a mismatch here.
    edges = [(0, 1)]
    params = np.array([0.9, 0.4])
    numpy_probs = np.abs(qaoa_state(params, 1, compute_costs(3, edges))) ** 2
    assert np.allclose(aer_probs(edges, params, 1, n=3), numpy_probs, atol=1e-10)


# ── Full solver ──────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def k4_aer():
    return run_qaoa_qiskit(4, K4, p=1, restarts=3, seed=0, shots=4000)


def test_aer_solver_reaches_the_same_cut_as_numpy(k4_aer):
    numpy_result = run_qaoa(4, K4, p=1, restarts=3, seed=0)
    assert k4_aer["exp_cut"] == pytest.approx(numpy_result["exp_cut"], abs=1e-6)


def test_aer_solver_returns_the_numpy_keys_plus_its_own(k4_aer):
    numpy_keys = {"p", "params", "exp_cut", "ratio", "probs", "evals", "time"}
    assert set(k4_aer) == numpy_keys | {"backend", "shots", "counts", "qasm"}
    assert k4_aer["backend"] == "qiskit_aer"
    assert k4_aer["qasm"].startswith("OPENQASM 2.0")


def test_shot_counts_match_the_probabilities(k4_aer):
    counts = k4_aer["counts"]
    assert sum(counts.values()) == 4000
    assert all(len(bits) == 4 for bits in counts)
    for bits, count in counts.items():
        # Bitstring "0101" is basis state 5, the same index NumPy uses.
        assert count / 4000 == pytest.approx(k4_aer["probs"][int(bits, 2)], abs=0.03)


def test_deadline_stops_the_aer_solver():
    class Expired(Exception):
        pass

    class ExpiredDeadline:
        def check(self):
            raise Expired

    with pytest.raises(Expired):
        run_qaoa_qiskit(4, K4, p=1, restarts=2, deadline=ExpiredDeadline())
