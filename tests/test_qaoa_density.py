"""Tests for the noisy density-matrix QAOA (solvers/qaoa_density.py)."""
import numpy as np
import pytest

from solvers.graph_utils import compute_costs
from solvers.qaoa_density import measured_probs, qaoa_rho, rho_probs
from solvers.qaoa_solver import qaoa_state

K4 = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
CYCLE4 = [(0, 1), (1, 2), (2, 3), (3, 0)]
GRAPHS = {"K4": K4, "cycle4": CYCLE4}


def random_params(p, seed):
    rng = np.random.default_rng(seed)
    return np.concatenate([rng.uniform(0, np.pi, p), rng.uniform(0, np.pi / 2, p)])


# ── Zero noise: must agree exactly with the NumPy statevector solver ────────

@pytest.mark.parametrize("graph", GRAPHS)
@pytest.mark.parametrize("p", [1, 2])
def test_zero_noise_state_matches_statevector(graph, p):
    edges = GRAPHS[graph]
    params = random_params(p, seed=p)
    psi = qaoa_state(params, p, compute_costs(4, edges))
    rho = qaoa_rho(params, p, 4, edges)
    assert np.allclose(rho, np.outer(psi, psi.conj()))  # same quantum state, not just same probabilities


@pytest.mark.parametrize("graph", GRAPHS)
def test_zero_noise_measured_probs_match_statevector(graph):
    edges = GRAPHS[graph]
    params = random_params(2, seed=5)
    expected = np.abs(qaoa_state(params, 2, compute_costs(4, edges))) ** 2
    got = measured_probs(params, 2, 4, edges, p1=0.0, p2=0.0, r01=0.0, r10=0.0)
    assert np.allclose(got, expected)
    assert np.isclose(got.sum(), 1.0)


def test_rho_probs_reads_the_diagonal():
    rho = qaoa_rho(random_params(1, seed=6), 1, 4, K4)
    assert np.allclose(rho_probs(rho), np.real(np.diag(rho)))
