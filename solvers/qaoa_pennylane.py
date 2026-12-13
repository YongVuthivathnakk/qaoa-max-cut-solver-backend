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


# ── Noisy circuit on PennyLane's default.mixed simulator ─────────────────────
# Must match solvers/qaoa_density.py exactly (that file is the reference):
#   - 1-qubit depolarizing (strength p1) after every H and RX
#   - 2-qubit depolarizing (strength p2) after every edge gate, acting on both qubits together
#   - readout error before measuring: a true 0 is read as 1 with chance r01, a true 1 as 0 with chance r10
#   - with scale s (odd), every gate G becomes G G^dag G ... (s gates in total), with noise after each one (ZNE)
#
# Noise strengths use Qiskit's convention (with probability p the qubits become fully random).
# PennyLane's DepolarizingChannel(q) applies X, Y or Z with probability q/3 each, which is the same channel
# when q = 3p/4. PennyLane has no built-in 2-qubit depolarizing channel, so it is built from its 16 Kraus
# operators with qml.QubitChannel.

_PAULIS = [np.eye(2), np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1.0, -1.0])]


def depolarizing_2q_kraus(p2: float) -> list[np.ndarray]:
    """Kraus operators of (1 - p2) rho + p2 I/4 (x) tr_ij rho: identity weight 1 - 15 p2/16, each other Pauli p2/16."""
    ops = []
    for a, Pa in enumerate(_PAULIS):
        for b, Pb in enumerate(_PAULIS):
            weight = 1 - 15 * p2 / 16 if a == b == 0 else p2 / 16
            ops.append(np.sqrt(weight) * np.kron(Pa, Pb))
    return ops


def readout_kraus(r01: float, r10: float) -> list[np.ndarray]:
    """Kraus operators that flip 0 -> 1 with chance r01 and 1 -> 0 with chance r10 (just before measuring)."""
    stay = np.diag([np.sqrt(1 - r01), np.sqrt(1 - r10)])
    one_to_zero = np.array([[0, np.sqrt(r10)], [0, 0]])
    zero_to_one = np.array([[0, 0], [np.sqrt(r01), 0]])
    return [stay, one_to_zero, zero_to_one]


def build_noisy_probs_fn(n: int, edges: list, p: int, p1: float = 0.0, p2: float = 0.0,
                         r01: float = 0.0, r10: float = 0.0, scale: int = 1):
    """Build the noisy circuit once and return f(params) -> measured probabilities of all 2**n cuts."""
    dev = qml.device("default.mixed", wires=n)
    kraus_2q = depolarizing_2q_kraus(p2) if p2 else None
    kraus_readout = readout_kraus(r01, r10) if (r01 or r10) else None

    def noise_1q(w):
        if p1:
            qml.DepolarizingChannel(3 * p1 / 4, wires=w)

    def noise_2q(i, j):
        if kraus_2q is not None:
            qml.QubitChannel(kraus_2q, wires=[i, j])

    def folded(gate, inverse, noise):
        """Apply gate, inverse, gate, ... (scale times in total) with noise after each one."""
        for m in range(scale):
            (gate if m % 2 == 0 else inverse)()
            noise()

    @qml.qnode(dev)
    def circuit(params):
        gammas, betas = params[:p], params[p:]
        for w in range(n):
            folded(lambda: qml.Hadamard(wires=w), lambda: qml.Hadamard(wires=w), lambda: noise_1q(w))
        for layer in range(p):
            g, b = gammas[layer], betas[layer]
            for i, j in edges:
                folded(lambda: qml.IsingZZ(-g, wires=[i, j]), lambda: qml.IsingZZ(g, wires=[i, j]),
                       lambda: noise_2q(i, j))
            for w in range(n):
                folded(lambda: qml.RX(2 * b, wires=w), lambda: qml.RX(-2 * b, wires=w), lambda: noise_1q(w))
        if kraus_readout is not None:
            for w in range(n):
                qml.QubitChannel(kraus_readout, wires=w)
        return qml.probs(wires=list(reversed(range(n))))

    return lambda params: np.asarray(circuit(np.asarray(params, dtype=float)))


def measured_probs_pennylane(params, p, n, edges, p1, p2, r01, r10, scale=1) -> np.ndarray:
    """PennyLane version of solvers.qaoa_density.measured_probs (same arguments, same result)."""
    return build_noisy_probs_fn(n, edges, p, p1, p2, r01, r10, scale)(params)
