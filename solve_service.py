"""Runs the real solvers for the API and builds the responses (models/response.py).

/api/solve: the noise-free QAOA runs on the simulator the request names (NumPy, Qiskit Aer or PennyLane), next to the
classical algorithms. With noise on, the noisy runs use the density-matrix model (solvers/qaoa_density.py), which
PennyLane's default.mixed reproduces exactly (tests/test_qaoa_pennylane.py).

Only fields that apply are set, because /api/solve leaves unset fields out of the response (exclude_unset).
"""
import time

import numpy as np

from limits import Deadline
from models.request import NoiseConfig, NoiseSweepRequest, SolveRequest
from models.response import (
    ClassicalResult, CvarResult, GateCount, GraphInfo, MitigatedPoint, NoisePoint, NoiseResult, QAOAResult,
    SolveResponse, SweepPoint, SweepResponse, ZneDetail,
)
from solvers import classical
from solvers.graph_utils import bitstr, compute_costs
from solvers.mitigation import readout_mitigate, run_zne
from solvers.noise_model import sample_counts
from solvers.qaoa_density import cvar, measured_probs, run_qaoa_noisy
from solvers.qaoa_pennylane import run_qaoa_pennylane
from solvers.qaoa_qiskit import run_qaoa_qiskit
from solvers.qaoa_solver import run_qaoa

CLASSICAL = {
    "brute_force": lambda n, edges, costs, seed: classical.brute_force(n, costs),
    "greedy": lambda n, edges, costs, seed: classical.greedy(n, edges, costs, seed=seed),
    "local_search": lambda n, edges, costs, seed: classical.local_search(n, costs, seed=seed),
    "random_sampling": lambda n, edges, costs, seed: classical.random_sampling(n, costs, seed=seed),
    "goemans_williamson": lambda n, edges, costs, seed: classical.goemans_williamson(n, edges, costs, seed=seed),
}


class Graph:
    def __init__(self, nodes: list[int], edges: list[tuple[int, int]]):
        self.n = len(nodes)
        self.edges = [tuple(e) for e in edges]
        self.costs = compute_costs(self.n, self.edges)
        self.max_cut = float(self.costs.max())
        self.is_optimal = self.costs == self.max_cut

    def ratio(self, cut: float) -> float:
        return cut / self.max_cut if self.max_cut > 0 else 0.0

    def as_dict(self, probs: np.ndarray) -> dict[str, float]:
        return {bitstr(z, self.n): float(probs[z]) for z in range(2 ** self.n)}

    @property
    def random_guess_ratio(self) -> float:
        return self.ratio(len(self.edges) / 2)


# ── /api/solve ───────────────────────────────────────────────────────────────

def solve(request: SolveRequest, deadline: Deadline) -> SolveResponse:
    graph = Graph(request.nodes, request.edges)
    qaoa = _qaoa(request, graph, deadline) if "qaoa" in request.algorithms else None
    classical_results = {
        algo: _classical(algo, graph, request.seed) for algo in request.algorithms if algo != "qaoa"
    }
    return SolveResponse(
        graph=GraphInfo(nodes=request.nodes, edges=request.edges, max_cut=graph.max_cut),
        qaoa=qaoa,
        classical=classical_results,
    )


def _classical(algo: str, graph: Graph, seed: int) -> ClassicalResult:
    t0 = time.time()
    result = CLASSICAL[algo](graph.n, graph.edges, graph.costs, seed)
    return ClassicalResult(
        cut=result["cut"],
        bitstring=bitstr(result["z"], graph.n),
        ratio=graph.ratio(result["cut"]),
        evaluations=result["evals"],
        time_seconds=time.time() - t0,
    )


def _run_ideal(request: SolveRequest, graph: Graph, deadline: Deadline) -> dict:
    """Noise-free QAOA on the simulator the request names. All three return the same keys."""
    common = dict(p=request.p, restarts=request.restarts, seed=request.seed, deadline=deadline)
    if request.backend == "qiskit_aer":
        return run_qaoa_qiskit(graph.n, graph.edges, shots=request.shots, **common)
    if request.backend == "pennylane":
        return run_qaoa_pennylane(graph.n, graph.edges, **common)
    return run_qaoa(graph.n, graph.edges, **common)


def _qaoa(request: SolveRequest, graph: Graph, deadline: Deadline) -> QAOAResult:
    result = _run_ideal(request, graph, deadline)
    p = request.p
    fields = dict(
        expected_cut=float(result["exp_cut"]),
        approximation_ratio=float(result["ratio"]),
        optimal_bitstrings=[bitstr(int(z), graph.n) for z in np.flatnonzero(graph.is_optimal)],
        probabilities=graph.as_dict(result["probs"]),
        params={"gamma": [float(v) for v in result["params"][:p]], "beta": [float(v) for v in result["params"][p:]]},
        p=p,
        evaluations=int(result["evals"]),
        time_seconds=float(result["time"]),
    )
    if request.backend != "numpy":
        fields["backend"] = result["backend"]
    if request.backend == "qiskit_aer":
        fields.update(shots=result["shots"], counts=result["counts"], circuit_qasm=result["qasm"])
    if request.noise is not None:
        fields["noise"] = _noise(request, graph, result, deadline)
    return QAOAResult(**fields)


# ── Noise ────────────────────────────────────────────────────────────────────

def _objective(request) -> tuple[str, float]:
    if request.objective is None:
        return "mean", 1.0
    return request.objective.type, request.objective.alpha


def _noisy_run(request, graph: Graph, p: int, p2: float, ideal_params: np.ndarray, warm_start: np.ndarray,
               deadline: Deadline) -> dict:
    """Pick the angles (trained on the noisy or the ideal objective), then run them on the noisy circuit.

    Returns the angles, the measured distribution (sampled from `shots` when set, like hardware) and, with shots,
    the best cut among the sampled bitstrings.
    """
    nc: NoiseConfig = request.noise
    r01, r10 = nc.flip_probs
    objective, alpha = _objective(request)

    if nc.train_on == "ideal" and objective == "mean":
        params = ideal_params   # the noise-free optimum already is the "train on ideal" answer
    else:
        params = run_qaoa_noisy(
            graph.n, graph.edges, graph.costs, p, request.restarts, request.seed, nc.p1, p2, r01, r10,
            shots=nc.shots, train_on=nc.train_on, shot_noise_in_optimizer=nc.shot_noise_in_optimizer,
            objective=objective, alpha=alpha, warm_start=warm_start, deadline=deadline,
        )["params"]

    probs = measured_probs(params, p, graph.n, graph.edges, nc.p1, p2, r01, r10)
    best_of_shots = None
    if nc.shots:
        counts = sample_counts(probs, nc.shots, request.seed)
        probs = counts / nc.shots
        best_of_shots = float(graph.costs[counts > 0].max())
    return dict(params=np.asarray(params), probs=probs, best_of_shots=best_of_shots)


def _point(graph: Graph, probs: np.ndarray, best_of_shots: float | None = None) -> NoisePoint:
    exp_cut = float(probs @ graph.costs)
    fields = dict(
        expected_cut=exp_cut,
        approximation_ratio=graph.ratio(exp_cut),
        p_optimal=float(probs[graph.is_optimal].sum()),
        probabilities=graph.as_dict(probs),
        most_frequent_bitstring=bitstr(int(np.argmax(probs)), graph.n),
    )
    if best_of_shots is not None:
        fields["best_of_shots"] = best_of_shots
    return NoisePoint(**fields)


def _noise(request: SolveRequest, graph: Graph, ideal: dict, deadline: Deadline) -> NoiseResult:
    nc, mc = request.noise, request.mitigation
    r01, r10 = nc.flip_probs
    p = request.p
    noisy = _noisy_run(request, graph, p, nc.p2, ideal["params"], ideal["params"], deadline)

    mitigated = []
    readout_fixed = None
    if mc is not None and mc.readout:
        readout_fixed = readout_mitigate(noisy["probs"], r01, r10, graph.n)
        exp_cut = float(readout_fixed @ graph.costs)
        mitigated.append(MitigatedPoint(
            name="readout", expected_cut=exp_cut, approximation_ratio=graph.ratio(exp_cut),
            p_optimal=float(readout_fixed[graph.is_optimal].sum()), probabilities=graph.as_dict(readout_fixed),
        ))
    if mc is not None and mc.zne:
        for name, base in (("zne", noisy["probs"]), ("readout+zne", readout_fixed)):
            if base is None:
                continue
            zne = run_zne(noisy["params"], p, graph.n, graph.edges, graph.costs, nc.p1, nc.p2, r01, r10,
                          mc.zne_factors, mc.zne_method, readout_fix=name == "readout+zne", deadline=deadline)
            mitigated.append(MitigatedPoint(
                name=name, expected_cut=zne["extrapolated"], approximation_ratio=graph.ratio(zne["extrapolated"]),
                probabilities=graph.as_dict(base),
                zne=ZneDetail(factors=zne["factors"], values=zne["values"], method=zne["method"], fit=zne["fit"]),
            ))

    fields = dict(
        model=NoiseConfig.model_validate(nc.model_dump()),   # every field set, so the response echoes all of them
        random_guess_ratio=graph.random_guess_ratio,
        gate_counts=GateCount(h=graph.n, rx=graph.n * p, rzz=len(graph.edges) * p,
                              cnot_equivalent=2 * len(graph.edges) * p),
        ideal=_point(graph, ideal["probs"]),
        noisy=_point(graph, noisy["probs"], noisy["best_of_shots"]),
        mitigated=mitigated,
    )
    objective, alpha = _objective(request)
    if objective == "cvar":
        fields["cvar"] = CvarResult(alpha=alpha, value=cvar(noisy["probs"], graph.costs, alpha))
    return NoiseResult(**fields)


# ── /api/noise-sweep ─────────────────────────────────────────────────────────

def noise_sweep(request: NoiseSweepRequest, deadline: Deadline) -> SweepResponse:
    """Re-optimize at every x. Depth sweep: each depth warm-starts from the previous depth's noisy angles plus a
    zero layer. p2 sweep: at p = 1, each point warm-starts from the previous point's angles."""
    graph = Graph(request.nodes, request.edges)
    mc = request.mitigation
    nc = request.noise
    r01, r10 = nc.flip_probs

    def ideal_run(p: int) -> dict:
        return run_qaoa(graph.n, graph.edges, p=p, restarts=request.restarts, seed=request.seed, deadline=deadline)

    points = []
    warm = None
    ideal = None if request.sweep.kind == "p" else ideal_run(1)
    for x in sorted(set(request.sweep.values)):
        if request.sweep.kind == "p":
            p, p2 = int(x), nc.p2
            ideal = ideal_run(p)
        else:
            p, p2 = 1, float(x)
        noisy = _noisy_run(request, graph, p, p2, ideal["params"], ideal["params"] if warm is None else warm, deadline)
        warm = noisy["params"]

        readout = zne = readout_zne = None
        if mc is not None and mc.readout:
            readout = graph.ratio(float(readout_mitigate(noisy["probs"], r01, r10, graph.n) @ graph.costs))
        if mc is not None and mc.zne:
            def extrapolate(readout_fix: bool) -> float:
                result = run_zne(noisy["params"], p, graph.n, graph.edges, graph.costs, nc.p1, p2, r01, r10,
                                 mc.zne_factors, mc.zne_method, readout_fix=readout_fix, deadline=deadline)
                return graph.ratio(result["extrapolated"])
            zne = extrapolate(False)
            if mc.readout:
                readout_zne = extrapolate(True)

        points.append(SweepPoint(
            x=float(x), ideal=float(ideal["ratio"]), noisy=graph.ratio(float(noisy["probs"] @ graph.costs)),
            readout=readout, zne=zne, readout_zne=readout_zne,
        ))
    return SweepResponse(random_guess_ratio=graph.random_guess_ratio, points=points)
