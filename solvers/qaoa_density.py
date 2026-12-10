"""Density-matrix QAOA with gate-level noise. Memory O(4^n): use n <= 8, p <= 3.

Circuit (same as the ideal one): |0>^n -> H on all (+1q noise) -> p x [ RZZ per edge (+2q noise);
RX(2 beta) per qubit (+1q noise) ]. With scale s (odd), every gate G is locally folded into
G (G^dag G)^((s-1)/2) with noise after each application, for zero-noise extrapolation.
"""
import time
import numpy as np
from scipy.optimize import minimize

from solvers.noise_model import (
    H_GATE, rx_matrix, apply_1q_unitary, apply_phase, edge_cut_indicator,
    depolarize_1q, depolarize_2q, apply_readout, sample_counts,
)


def _noisy_1q(rho, U, k, n, p1, scale):
    for m in range(scale):
        rho = apply_1q_unitary(rho, U if m % 2 == 0 else U.conj().T, k, n)
        rho = depolarize_1q(rho, p1, k, n)
    return rho


def _noisy_phase(rho, phase, i, j, n, p2, scale):
    for m in range(scale):
        rho = apply_phase(rho, phase if m % 2 == 0 else phase.conj())
        rho = depolarize_2q(rho, p2, i, j, n)
    return rho


def qaoa_rho(params, p, n, edges, p1=0.0, p2=0.0, scale=1) -> np.ndarray:
    """params = [gamma_0..gamma_{p-1}, beta_0..beta_{p-1}] (our convention)."""
    gammas, betas = params[:p], params[p:]
    cuts = [edge_cut_indicator(i, j, n) for i, j in edges]
    rho = np.zeros((2 ** n, 2 ** n), dtype=complex)
    rho[0, 0] = 1.0
    for k in range(n):
        rho = _noisy_1q(rho, H_GATE, k, n, p1, scale)
    for g, b in zip(gammas, betas):
        for (i, j), c in zip(edges, cuts):
            rho = _noisy_phase(rho, np.exp(-1j * g * c), i, j, n, p2, scale)
        rx = rx_matrix(2 * b)
        for k in range(n):
            rho = _noisy_1q(rho, rx, k, n, p1, scale)
    return rho


def rho_probs(rho: np.ndarray) -> np.ndarray:
    return np.clip(np.real(np.diag(rho)), 0, None)


def measured_probs(params, p, n, edges, p1, p2, r01, r10, scale=1) -> np.ndarray:
    """Exact measured distribution: noisy circuit followed by readout error."""
    return apply_readout(rho_probs(qaoa_rho(params, p, n, edges, p1, p2, scale)), r01, r10, n)


def cvar(probs: np.ndarray, costs: np.ndarray, alpha: float) -> float:
    """Average cut over the best alpha fraction of probability mass (alpha=1 is the mean)."""
    order = np.argsort(costs)[::-1]
    mass = np.clip(probs[order], 0, None)
    mass = mass / mass.sum()
    taken = np.minimum(mass, np.clip(alpha - (np.cumsum(mass) - mass), 0, None))
    return float(np.dot(taken, costs[order]) / taken.sum())


def run_qaoa_noisy(
    n: int,
    edges: list,
    costs: np.ndarray,
    p: int,
    restarts: int,
    seed: int,
    p1: float,
    p2: float,
    r01: float,
    r10: float,
    shots: int | None = None,
    train_on: str = "noisy",
    shot_noise_in_optimizer: bool = False,
    objective: str = "mean",
    alpha: float = 1.0,
    warm_start: np.ndarray | None = None,
    deadline=None,
) -> dict:
    """Multi-restart COBYLA under the chosen training mode. Returns params, evals, time."""
    from solvers.qaoa_solver import qaoa_state

    def distribution(x):
        if train_on == "ideal":
            return np.abs(qaoa_state(x, p, costs)) ** 2
        return measured_probs(x, p, n, edges, p1, p2, r01, r10)

    sample_rng = np.random.default_rng(seed + 1)

    def obj(x):
        if deadline is not None:
            deadline.check()
        probs = distribution(x)
        if shot_noise_in_optimizer and shots:
            probs = sample_counts(probs, shots, int(sample_rng.integers(1 << 31))) / shots
        return -(cvar(probs, costs, alpha) if objective == "cvar" else float(probs @ costs))

    rng = np.random.default_rng(seed)
    starts = [np.concatenate([rng.uniform(0, np.pi, p), rng.uniform(0, np.pi / 2, p)])
              for _ in range(restarts)]
    if warm_start is not None:
        q = len(warm_start) // 2
        starts.append(np.concatenate([warm_start[:q], np.zeros(p - q), warm_start[q:], np.zeros(p - q)]))

    best_x, best_f, evals, t0 = None, np.inf, 0, time.time()
    for x0 in starts:
        res = minimize(obj, x0, method="COBYLA", options={"maxiter": 500, "rhobeg": 0.3})
        evals += res.nfev
        if res.fun < best_f:
            best_x, best_f = res.x, res.fun

    return dict(params=best_x, evals=evals, time=time.time() - t0)
