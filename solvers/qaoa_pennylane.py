"""QAOA for Max-Cut as a PennyLane quantum circuit.

Same circuit and angles as solvers/qaoa_solver.py (NumPy) and solvers/qaoa_qiskit.py (Qiskit Aer):
|0>^n -> H on every qubit -> p x [ IsingZZ(-gamma) on every edge ; RX(2 beta) on every qubit ].

Why IsingZZ(-gamma): PennyLane defines IsingZZ(phi) = exp(-i phi/2 Z_i Z_j). The cost layer is e^{-i gamma C} with
C = sum_e (1 - Z_i Z_j) / 2, which equals prod_e e^{+i gamma Z_i Z_j / 2} up to a global phase, i.e. IsingZZ(-gamma).
The mixer e^{-i beta X} is RX(2 beta).

Bit order: qml.probs puts the first listed wire on the left of the basis index. Listing the wires in reverse
puts node 0 on the right, so index bit i is node i, the same as graph_utils and Qiskit.
"""
import time

import numpy as np
import pennylane as qml
from scipy.optimize import minimize

from solvers.graph_utils import compute_costs

BACKEND_NAME = "pennylane"


def build_probs_fn(n: int, edges: list, p: int):
    """Build the circuit once and return f(params) -> probabilities of all 2**n cuts.

    params = [gamma_0, ..., gamma_{p-1}, beta_0, ..., beta_{p-1}] (same as the NumPy solver).
    """
    dev = qml.device("default.qubit", wires=n)

    @qml.qnode(dev)
    def circuit(params):
        gammas, betas = params[:p], params[p:]
        for w in range(n):
            qml.Hadamard(wires=w)
        for layer in range(p):
            for i, j in edges:
                qml.IsingZZ(-gammas[layer], wires=[i, j])   # cost layer
            for w in range(n):
                qml.RX(2 * betas[layer], wires=w)          # mixer layer
        return qml.probs(wires=list(reversed(range(n))))

    return lambda params: np.asarray(circuit(np.asarray(params, dtype=float)))


def qaoa_probs_pennylane(params: np.ndarray, p: int, n: int, edges: list) -> np.ndarray:
    """Probabilities of all 2**n cuts for one set of angles (noiseless)."""
    return build_probs_fn(n, edges, p)(params)


def run_qaoa_pennylane(n: int, edges: list, p: int = 1, restarts: int = 30, seed: int = 0, deadline=None) -> dict:
    """Multi-restart COBYLA QAOA on PennyLane's default.qubit simulator.

    Returns the same keys as solvers.qaoa_solver.run_qaoa (exp_cut, ratio, probs, params, p, evals, time)
    plus backend. Same starting angles and optimizer settings as the NumPy and Qiskit solvers.
    """
    costs = compute_costs(n, edges)
    max_cut = costs.max()
    probabilities = build_probs_fn(n, edges, p)   # built once; each evaluation only changes the angles

    def neg_expected_cut(params: np.ndarray) -> float:
        if deadline is not None:
            deadline.check()
        return -float(probabilities(params) @ costs)

    rng = np.random.default_rng(seed)
    best = None
    t0 = time.time()
    n_evals = 0
    for _ in range(restarts):
        if deadline is not None:
            deadline.check()
        x0 = np.concatenate([rng.uniform(0, np.pi, p), rng.uniform(0, np.pi / 2, p)])
        res = minimize(neg_expected_cut, x0, method="COBYLA", options={"maxiter": 500, "rhobeg": 0.3})
        n_evals += res.nfev
        if best is None or res.fun < best.fun:
            best = res

    exp_cut_val = -best.fun
    return dict(
        p=p,
        params=best.x,
        exp_cut=exp_cut_val,
        ratio=exp_cut_val / max_cut if max_cut > 0 else 0.0,
        probs=probabilities(best.x),
        evals=n_evals,
        time=time.time() - t0,
        backend=BACKEND_NAME,
    )
