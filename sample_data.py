"""Sample responses for the API contract, so the frontend can be built before the real solvers are connected.

The shapes are exactly the real ones (models/response.py) and the numbers are consistent with each other
(probabilities add to 1, expected cut = probabilities x cut values), but they are made up: no circuit is run.
Part B of the Backend 2 plan replaces these calls in main.py with the real solvers.
"""
import numpy as np

from models.request import NoiseConfig, NoiseSweepRequest, SolveRequest
from models.response import (
    ClassicalResult, CvarResult, GateCount, GraphInfo, MitigatedPoint, NoisePoint, NoiseResult, QAOAResult,
    SolveResponse, SweepPoint, SweepResponse, ZneDetail,
)
from solvers.graph_utils import bitstr, compute_costs

SAMPLE_EVALUATIONS = {"brute_force": None, "greedy": None, "local_search": 40, "random_sampling": 100,
                      "goemans_williamson": 50}


def _graph(nodes, edges):
    n = len(nodes)
    edges = [tuple(e) for e in edges]
    costs = compute_costs(n, edges)
    return n, edges, costs, float(costs.max())


def _sample_probs(costs: np.ndarray) -> np.ndarray:
    """Made-up distribution that favours good cuts, like a trained QAOA circuit does."""
    weights = costs ** 2
    return weights / weights.sum()


def _blend(probs: np.ndarray, amount: float) -> np.ndarray:
    """Mix with the uniform distribution: what noise does to a result."""
    return (1 - amount) * probs + amount / len(probs)


def _as_dict(probs: np.ndarray, n: int) -> dict[str, float]:
    return {bitstr(z, n): float(probs[z]) for z in range(2 ** n)}


def sample_solve(request: SolveRequest) -> SolveResponse:
    n, edges, costs, max_cut = _graph(request.nodes, request.edges)
    ratio = lambda value: value / max_cut if max_cut > 0 else 0.0
    optimal = [bitstr(z, n) for z in range(2 ** n) if costs[z] == max_cut]

    qaoa = None
    if "qaoa" in request.algorithms:
        probs = _sample_probs(costs)
        exp_cut = float(probs @ costs)
        fields = dict(
            expected_cut=exp_cut, approximation_ratio=ratio(exp_cut), optimal_bitstrings=optimal,
            probabilities=_as_dict(probs, n),
            params={"gamma": [0.5] * request.p, "beta": [0.3] * request.p},
            p=request.p, evaluations=60 * request.restarts, time_seconds=0.1,
        )
        if request.backend != "numpy":
            fields["backend"] = request.backend
        if request.backend == "qiskit_aer":
            counts = np.random.default_rng(request.seed).multinomial(request.shots, probs)
            fields.update(
                shots=request.shots,
                counts={bitstr(z, n): int(c) for z, c in sorted(enumerate(counts), key=lambda zc: -zc[1]) if c},
                circuit_qasm="OPENQASM 2.0;\n// sample data: the real circuit is returned once the solver is connected",
            )
        if request.noise is not None:
            fields["noise"] = _sample_noise(request, n, edges, costs, max_cut, probs)
        qaoa = QAOAResult(**fields)

    best = optimal[0]
    classical = {
        algo: ClassicalResult(cut=max_cut, bitstring=best, ratio=1.0,
                              evaluations=SAMPLE_EVALUATIONS[algo] or 2 ** n, time_seconds=0.001)
        for algo in request.algorithms if algo != "qaoa"
    }
    return SolveResponse(graph=GraphInfo(nodes=request.nodes, edges=request.edges, max_cut=max_cut),
                         qaoa=qaoa, classical=classical)


def _sample_noise(request: SolveRequest, n, edges, costs, max_cut, ideal) -> NoiseResult:
    nc, mc = request.noise, request.mitigation
    ratio = lambda value: value / max_cut if max_cut > 0 else 0.0
    is_optimal = costs == max_cut
    r01, r10 = nc.flip_probs
    gate_damage = min(0.9, 3 * nc.p1 + 2 * nc.p2)
    noisy = _blend(ideal, gate_damage + (r01 + r10))

    def point(probs, best_of_shots=None) -> NoisePoint:
        exp_cut = float(probs @ costs)
        return NoisePoint(expected_cut=exp_cut, approximation_ratio=ratio(exp_cut),
                          p_optimal=float(probs[is_optimal].sum()), probabilities=_as_dict(probs, n),
                          most_frequent_bitstring=bitstr(int(np.argmax(probs)), n), best_of_shots=best_of_shots)

    mitigated = []
    readout_fixed = _blend(ideal, gate_damage)
    if mc is not None and mc.readout:
        exp_cut = float(readout_fixed @ costs)
        mitigated.append(MitigatedPoint(name="readout", expected_cut=exp_cut, approximation_ratio=ratio(exp_cut),
                                        p_optimal=float(readout_fixed[is_optimal].sum()),
                                        probabilities=_as_dict(readout_fixed, n)))
    if mc is not None and mc.zne:
        for name, base in (("zne", noisy), ("readout+zne", readout_fixed if mc.readout else None)):
            if base is None:
                continue
            values = [float(_blend(base, min(0.95, 0.05 * (s - 1))) @ costs) for s in mc.zne_factors]
            fit = np.polyfit(mc.zne_factors, values, 1)
            extrapolated = float(np.polyval(fit, 0.0))
            mitigated.append(MitigatedPoint(
                name=name, expected_cut=extrapolated, approximation_ratio=ratio(extrapolated),
                probabilities=_as_dict(base, n),
                zne=ZneDetail(factors=mc.zne_factors, values=values, method=mc.zne_method, fit=fit.tolist()),
            ))

    cvar = None
    if request.objective is not None and request.objective.type == "cvar":
        cvar = CvarResult(alpha=request.objective.alpha, value=max_cut)

    return NoiseResult(
        model=NoiseConfig.model_validate(nc.model_dump()),
        random_guess_ratio=ratio(len(edges) / 2),
        gate_counts=GateCount(h=n, rx=n * request.p, rzz=len(edges) * request.p,
                              cnot_equivalent=2 * len(edges) * request.p),
        ideal=point(ideal),
        noisy=point(noisy, best_of_shots=max_cut if nc.shots else None),
        mitigated=mitigated,
        cvar=cvar,
    )


def sample_noise_sweep(request: NoiseSweepRequest) -> SweepResponse:
    _, edges, _, max_cut = _graph(request.nodes, request.edges)
    mc = request.mitigation
    points = []
    for x in sorted(request.sweep.values):
        if request.sweep.kind == "p":
            ideal, noisy = 0.85 + 0.04 * x, 0.85 - 0.03 * x        # deeper: better ideally, worse with noise
        else:
            ideal, noisy = 0.92, 0.92 - 1.5 * x                    # more 2-qubit noise: worse
        readout = noisy + 0.02 if mc is not None and mc.readout else None
        zne = (noisy + ideal) / 2 if mc is not None and mc.zne else None
        both = (readout + ideal) / 2 if readout is not None and zne is not None else None
        points.append(SweepPoint(x=float(x), ideal=ideal, noisy=noisy, readout=readout, zne=zne, readout_zne=both))
    return SweepResponse(random_guess_ratio=(len(edges) / 2) / max_cut, points=points)
