"""Tests for the noisy density-matrix QAOA (solvers/qaoa_density.py)."""
import numpy as np
import pytest

from solvers.graph_utils import compute_costs
from solvers.qaoa_density import cvar, measured_probs, qaoa_rho, rho_probs, run_qaoa_noisy
from solvers.qaoa_solver import qaoa_state, run_qaoa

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


# ── Noise lowers the result; folding only adds noise ─────────────────────────

@pytest.fixture(scope="module")
def k4_best_params():
    """Good p=1 angles for K4 (expected cut ~3.7), found once and shared by the tests below."""
    return run_qaoa(4, K4, p=1, restarts=5, seed=0)["params"]


def k4_expected_cut(params, p1=0.0, p2=0.0, r01=0.0, r10=0.0, scale=1):
    probs = measured_probs(params, 1, 4, K4, p1, p2, r01, r10, scale=scale)
    return float(probs @ compute_costs(4, K4))


def test_gate_noise_lowers_expected_cut(k4_best_params):
    clean = k4_expected_cut(k4_best_params)
    weak = k4_expected_cut(k4_best_params, p1=0.01, p2=0.02)
    strong = k4_expected_cut(k4_best_params, p1=0.05, p2=0.10)
    assert clean > weak > strong


def test_readout_error_lowers_expected_cut(k4_best_params):
    assert k4_expected_cut(k4_best_params, r01=0.05, r10=0.05) < k4_expected_cut(k4_best_params)


def test_full_noise_gives_a_random_cut(k4_best_params):
    # With every gate fully depolarizing, the result is a random split: |E| / 2 = 3 cut edges.
    assert k4_expected_cut(k4_best_params, p1=1.0, p2=1.0) == pytest.approx(len(K4) / 2)


@pytest.mark.parametrize("scale", [3, 5])
def test_folding_without_noise_changes_nothing(k4_best_params, scale):
    # G (G^dag G) ... = G, so with no noise every folding scale is the same circuit.
    rho_1 = qaoa_rho(k4_best_params, 1, 4, K4, scale=1)
    rho_s = qaoa_rho(k4_best_params, 1, 4, K4, scale=scale)
    assert np.allclose(rho_s, rho_1)


def test_folding_with_noise_amplifies_it(k4_best_params):
    # ZNE relies on this: more folds -> more noise -> lower expected cut.
    cuts = [k4_expected_cut(k4_best_params, p1=0.01, p2=0.02, scale=s) for s in (1, 3, 5)]
    assert cuts[0] > cuts[1] > cuts[2]


# ── CVaR objective ───────────────────────────────────────────────────────────
# CVaR(alpha) = average cut over the best alpha share of the probability.

def test_cvar_with_alpha_1_is_the_mean():
    costs = compute_costs(4, K4)
    probs = np.random.default_rng(13).dirichlet(np.ones(16))
    assert cvar(probs, costs, 1.0) == pytest.approx(float(probs @ costs))


def test_cvar_with_small_alpha_is_the_best_cut():
    # Uniform over K4's 16 cuts: 6/16 of the mass already has the max cut of 4.
    costs = compute_costs(4, K4)
    assert cvar(np.full(16, 1 / 16), costs, 0.1) == pytest.approx(4.0)


def test_cvar_is_never_below_the_mean():
    costs = compute_costs(4, K4)
    probs = np.random.default_rng(14).dirichlet(np.ones(16))
    mean = float(probs @ costs)
    assert all(cvar(probs, costs, a) >= mean - 1e-12 for a in (0.1, 0.25, 0.5, 0.9))


# ── Noisy optimizer ──────────────────────────────────────────────────────────

NOISE = dict(p1=0.01, p2=0.02, r01=0.02, r10=0.03)


def run_noisy_k4(p=1, restarts=3, seed=0, **kwargs):
    settings = {**NOISE, **kwargs}
    return run_qaoa_noisy(4, K4, compute_costs(4, K4), p, restarts, seed, **settings)


def test_noisy_optimizer_returns_params_and_is_repeatable():
    first, second = run_noisy_k4(), run_noisy_k4()
    assert set(first) == {"params", "evals", "time"}
    assert len(first["params"]) == 2 and first["evals"] > 0
    assert np.array_equal(first["params"], second["params"])


def test_noisy_optimizer_beats_a_random_cut():
    params = run_noisy_k4()["params"]
    assert k4_expected_cut(params, **NOISE) > len(K4) / 2


def test_training_on_ideal_matches_the_numpy_solver():
    # train_on="ideal" optimizes the noiseless statevector, like run_qaoa with the same seed and starts.
    # Compare the cut, not the angles: several different angle pairs give the same best cut.
    noisy = run_noisy_k4(restarts=3, seed=4, train_on="ideal")
    ideal = run_qaoa(4, K4, p=1, restarts=3, seed=4)
    assert k4_expected_cut(noisy["params"]) == pytest.approx(ideal["exp_cut"], abs=1e-6)


def test_cvar_objective_runs():
    params = run_noisy_k4(objective="cvar", alpha=0.25)["params"]
    assert len(params) == 2


def test_warm_start_from_a_shallower_circuit():
    # p=1 angles are padded with zeros and added as one more starting point for p=2.
    p1_params = run_noisy_k4()["params"]
    params = run_noisy_k4(p=2, restarts=1, warm_start=p1_params)["params"]
    assert len(params) == 4


def test_deadline_stops_the_noisy_optimizer():
    class Expired(Exception):
        pass

    class ExpiredDeadline:
        def check(self):
            raise Expired

    with pytest.raises(Expired):
        run_noisy_k4(deadline=ExpiredDeadline())
