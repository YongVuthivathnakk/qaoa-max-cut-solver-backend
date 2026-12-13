"""Correctness tests for the NumPy QAOA solver (solvers/graph_utils.py and solvers/qaoa_solver.py)."""
import numpy as np
import pytest

from solvers.graph_utils import bitstr, compute_costs, cut_value
from solvers.qaoa_solver import apply_mixer, expected_cut, qaoa_state, run_qaoa

K4 = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
CYCLE4 = [(0, 1), (1, 2), (2, 3), (3, 0)]


# ── Graph utilities ──────────────────────────────────────────────────────────

def test_k4_max_cut_is_4_and_reached_by_every_2_2_split():
    costs = compute_costs(4, K4)
    assert costs.max() == 4
    assert np.count_nonzero(costs == 4) == 6  # choose 2 of 4 nodes for one side


def test_cycle4_max_cut_is_4_and_reached_only_by_alternating_cuts():
    costs = compute_costs(4, CYCLE4)
    best = {bitstr(int(z), 4) for z in np.flatnonzero(costs == costs.max())}
    assert costs.max() == 4
    assert best == {"0101", "1010"}


def test_bit_order_puts_node_0_on_the_right():
    # Basis state 1 puts node 0 on the other side; state 4 moves node 2 instead.
    costs = compute_costs(3, [(0, 1)])
    assert bitstr(1, 3) == "001"
    assert costs[1] == 1 and cut_value(1, [(0, 1)]) == 1
    assert costs[4] == 0


# ── Statevector ──────────────────────────────────────────────────────────────

@pytest.mark.parametrize("p", [1, 2, 3])
def test_state_is_normalized(p):
    costs = compute_costs(4, K4)
    params = np.random.default_rng(1).uniform(0, np.pi, 2 * p)
    psi = qaoa_state(params, p, costs)
    assert np.isclose(np.sum(np.abs(psi) ** 2), 1.0)


def test_zero_angles_give_uniform_distribution():
    costs = compute_costs(4, K4)
    psi = qaoa_state(np.zeros(2), 1, costs)
    assert np.allclose(np.abs(psi) ** 2, 1 / 16)
    assert np.isclose(expected_cut(np.zeros(2), 1, costs), len(K4) / 2)


def test_mixer_matches_explicit_rx_on_every_qubit():
    beta = 0.37
    c, s = np.cos(beta), np.sin(beta)
    rx = np.array([[c, -1j * s], [-1j * s, c]])  # RX(2 beta) = exp(-i beta X)
    rng = np.random.default_rng(2)
    psi = rng.normal(size=8) + 1j * rng.normal(size=8)
    psi /= np.linalg.norm(psi)
    assert np.allclose(apply_mixer(psi, beta, 3), np.kron(np.kron(rx, rx), rx) @ psi)


# ── Optimizer ────────────────────────────────────────────────────────────────

def test_cycle4_p1_reaches_known_optimum():
    # For a triangle-free 2-regular graph, the best p=1 QAOA expectation is 0.75 per edge.
    result = run_qaoa(4, CYCLE4, p=1, restarts=10, seed=0)
    assert result["exp_cut"] == pytest.approx(3.0, abs=1e-3)
    assert result["ratio"] == pytest.approx(0.75, abs=1e-3)


def test_k4_result_is_valid_and_reproducible():
    first = run_qaoa(4, K4, p=1, restarts=5, seed=7)
    second = run_qaoa(4, K4, p=1, restarts=5, seed=7)

    assert set(first) == {"p", "params", "exp_cut", "ratio", "probs", "evals", "time"}
    assert len(first["params"]) == 2 and len(first["probs"]) == 16
    assert np.isclose(first["probs"].sum(), 1.0)
    assert len(K4) / 2 < first["exp_cut"] <= 4  # better than a random cut, never above the max
    assert 0 < first["ratio"] <= 1
    assert first["exp_cut"] == second["exp_cut"]
    assert np.array_equal(first["params"], second["params"])


def test_deeper_circuit_is_at_least_as_good():
    p1 = run_qaoa(4, K4, p=1, restarts=10, seed=0)["exp_cut"]
    p2 = run_qaoa(4, K4, p=2, restarts=10, seed=0)["exp_cut"]
    assert p2 >= p1 - 1e-3


def test_deadline_stops_the_solver():
    """Backend 2 passes an object whose check() raises when the time limit is reached."""
    class Expired(Exception):
        pass

    class ExpiredDeadline:
        def check(self):
            raise Expired

    with pytest.raises(Expired):
        run_qaoa(4, K4, p=1, restarts=5, seed=0, deadline=ExpiredDeadline())


def test_deadline_is_checked_during_a_restart():
    """One long restart must not run past the time limit: the check happens on every evaluation."""
    class Expired(Exception):
        pass

    class ExpiresAfter:
        def __init__(self, checks):
            self.left = checks

        def check(self):
            self.left -= 1
            if self.left < 0:
                raise Expired

    # Only 1 restart: before the fix there was just one check (before the restart), so this never stopped.
    with pytest.raises(Expired):
        run_qaoa(4, K4, p=1, restarts=1, seed=0, deadline=ExpiresAfter(checks=5))
