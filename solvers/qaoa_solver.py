"""QAOA statevector solver for Max-Cut (pure numpy, no quantum SDK needed)."""
import time
import numpy as np
from scipy.optimize import minimize


def apply_mixer(psi: np.ndarray, beta: float, n: int) -> np.ndarray:
    """Apply RX(2*beta) mixer on every qubit via numpy tensor contraction."""
    c, s = np.cos(beta), -1j * np.sin(beta)
    rx = np.array([[c, s], [s, c]])
    psi = psi.reshape((2,) * n)
    for ax in range(n):
        psi = np.moveaxis(np.tensordot(rx, psi, axes=([1], [ax])), 0, ax)
    return psi.reshape(-1)


def qaoa_state(params: np.ndarray, p: int, costs: np.ndarray) -> np.ndarray:
    """Compute QAOA statevector after p layers.

    params = [gamma_0, ..., gamma_{p-1}, beta_0, ..., beta_{p-1}]
    """
    n = int(np.log2(len(costs)))
    gammas, betas = params[:p], params[p:]
    psi = np.ones(len(costs), dtype=complex) / np.sqrt(len(costs))  # |+>^n
    for g, b in zip(gammas, betas):
        psi = psi * np.exp(-1j * g * costs)   # cost layer: e^{-i gamma C}
        psi = apply_mixer(psi, b, n)           # mixer layer: e^{-i beta B}
    return psi


def expected_cut(params: np.ndarray, p: int, costs: np.ndarray) -> float:
    """Compute expected cut value <psi|C|psi>."""
    psi = qaoa_state(params, p, costs)
    return float(np.sum(np.abs(psi) ** 2 * costs))


def run_qaoa(n: int, edges: list, p: int = 1, restarts: int = 30, seed: int = 0, deadline=None) -> dict:
    """Multi-restart COBYLA optimizer for QAOA.

    Returns dict with keys: exp_cut, ratio, probs, params, p, evals, time
    """
    from solvers.graph_utils import compute_costs
    costs = compute_costs(n, edges)
    max_cut = costs.max()

    def neg_expected_cut(x: np.ndarray) -> float:
        # Check the time limit on every evaluation (like the Qiskit and PennyLane solvers), not only
        # between restarts, so one long restart can't run past the API's limit.
        if deadline is not None:
            deadline.check()
        return -expected_cut(x, p, costs)

    rng = np.random.default_rng(seed)
    best = None
    t0 = time.time()
    n_evals = 0

    for _ in range(restarts):
        if deadline is not None:
            deadline.check()
        x0 = np.concatenate([
            rng.uniform(0, np.pi, p),
            rng.uniform(0, np.pi / 2, p)
        ])
        res = minimize(
            neg_expected_cut,
            x0,
            method="COBYLA",
            options={"maxiter": 500, "rhobeg": 0.3}
        )
        n_evals += res.nfev
        if best is None or res.fun < best.fun:
            best = res

    probs = np.abs(qaoa_state(best.x, p, costs)) ** 2
    exp_cut_val = -best.fun
    ratio = exp_cut_val / max_cut if max_cut > 0 else 0.0

    return dict(
        p=p,
        params=best.x,
        exp_cut=exp_cut_val,
        ratio=ratio,
        probs=probs,
        evals=n_evals,
        time=time.time() - t0,
    )
