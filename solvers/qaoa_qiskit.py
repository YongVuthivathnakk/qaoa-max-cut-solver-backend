"""QAOA for Max-Cut as a Qiskit quantum circuit, run on the Qiskit Aer simulator.

Circuit: |0>^n -> H on every qubit -> p x [ RZZ(-gamma) on every edge ; RX(2 beta) on every qubit ] -> measure.
Node i is qubit i, so Qiskit's bitstrings (qubit 0 on the right) match bitstr() in graph_utils.

The cost layer e^{-i gamma C} with C = sum_e (1 - Z_i Z_j) / 2 equals, up to a global phase,
prod_e e^{+i gamma Z_i Z_j / 2} = prod_e RZZ(-gamma). The mixer e^{-i beta X} is RX(2 beta). These are the
same angles as solvers/qaoa_solver.py, so both backends give the same state for the same parameters.

COBYLA tunes gamma and beta on the exact expectation that Aer reports (save_probabilities), which keeps the
optimizer stable. The final angles are then run as a measured circuit with a finite number of shots, which
gives the counts a quantum computer would return.
"""
import time

import numpy as np
from qiskit import QuantumCircuit, qasm2, transpile
from qiskit.circuit import ParameterVector
from qiskit_aer import AerSimulator
from scipy.optimize import minimize

from solvers.graph_utils import compute_costs

BACKEND_NAME = "qiskit_aer"


def build_qaoa_circuit(n: int, edges: list, p: int, measure: bool) -> tuple[QuantumCircuit, ParameterVector, ParameterVector]:
    """Parameterized QAOA circuit with p layers. Returns (circuit, gammas, betas)."""
    gammas = ParameterVector("γ", p)
    betas = ParameterVector("β", p)
    qc = QuantumCircuit(n, name=f"QAOA p={p}")
    qc.h(range(n))
    for layer in range(p):
        qc.barrier()
        for i, j in edges:
            qc.rzz(-gammas[layer], i, j)   # cost unitary e^{-i gamma C}
        for q in range(n):
            qc.rx(2 * betas[layer], q)     # mixer unitary e^{-i beta B}
    if measure:
        qc.measure_all()
    else:
        qc.save_probabilities()
    return qc, gammas, betas


def _bind(qc: QuantumCircuit, gammas, betas, params: np.ndarray, p: int) -> QuantumCircuit:
    values = {g: float(v) for g, v in zip(gammas, params[:p])}
    values.update({b: float(v) for b, v in zip(betas, params[p:])})
    return qc.assign_parameters(values)


def run_qaoa_qiskit(n: int, edges: list, p: int = 1, restarts: int = 30, seed: int = 0,
                    shots: int = 1024, deadline=None) -> dict:
    """Multi-restart COBYLA QAOA on Qiskit Aer.

    Returns the same keys as solvers.qaoa_solver.run_qaoa (exp_cut, ratio, probs, params, p, evals, time)
    plus backend, shots, counts and qasm.
    """
    costs = compute_costs(n, edges)
    max_cut = costs.max()
    sim = AerSimulator(method="statevector", seed_simulator=seed)

    exact_qc, gammas, betas = build_qaoa_circuit(n, edges, p, measure=False)
    exact_qc = transpile(exact_qc, sim)   # once; each evaluation only binds the angles

    def probabilities(params: np.ndarray) -> np.ndarray:
        result = sim.run(_bind(exact_qc, gammas, betas, params, p)).result()
        return np.asarray(result.data(0)["probabilities"], dtype=float)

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

    probs = probabilities(best.x)

    # Measure the final circuit shot by shot, as on quantum hardware
    measured_qc, gammas_m, betas_m = build_qaoa_circuit(n, edges, p, measure=True)
    bound = _bind(measured_qc, gammas_m, betas_m, best.x, p)
    counts = sim.run(transpile(bound, sim), shots=shots).result().get_counts()

    exp_cut_val = -best.fun
    return dict(
        p=p,
        params=best.x,
        exp_cut=exp_cut_val,
        ratio=exp_cut_val / max_cut if max_cut > 0 else 0.0,
        probs=probs,
        evals=n_evals,
        time=time.time() - t0,
        backend=BACKEND_NAME,
        shots=shots,
        counts={k: int(v) for k, v in sorted(counts.items(), key=lambda kv: -kv[1])},
        qasm=qasm2.dumps(bound),
    )
