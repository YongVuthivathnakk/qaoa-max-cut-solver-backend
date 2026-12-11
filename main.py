"""FastAPI application for the QAOA Max-Cut solver.

The endpoints follow the API contract (models/request.py and models/response.py).
/api/solve runs the real solvers: QAOA on Qiskit Aer, PennyLane or NumPy, plus the classical baselines, and
with "noise" set, the noisy density-matrix simulation with error mitigation.
/api/noise-sweep repeats the noisy solve over a list of depths p or 2-qubit noise levels p2.
"""
import os

import numpy as np
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from limits import solve_slot
from models.request import MitigationConfig, NoiseConfig, NoiseSweepRequest, ObjectiveConfig, SolveRequest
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
from solvers.qaoa_solver import qaoa_state, run_qaoa

app = FastAPI(title="QAOA Max-Cut Solver API", version="0.1.0")

# Which web pages may call this API from the browser (CORS). The frontend on this computer is always allowed, on
# any port (port 3000 is often taken by another program). A deployed frontend is added with the ALLOWED_ORIGINS
# environment variable, a comma-separated list such as "https://our-app.vercel.app".
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in os.environ.get("ALLOWED_ORIGINS", "").split(",") if o.strip()],
    allow_origin_regex=r"http://(localhost|127\.0\.0\.1)(:\d+)?",
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health():
    return {"status": "ok"}


# exclude_unset leaves out fields that don't apply, e.g. no "noise" key when noise is off
@app.post("/api/solve", response_model=SolveResponse, response_model_exclude_unset=True)
def solve(request: SolveRequest) -> SolveResponse:
    # solve_slot answers 503 when the server is busy and 504 when the solve passes the time limit
    with solve_slot() as deadline:
        return _solve(request, deadline)


@app.post("/api/noise-sweep", response_model=SweepResponse)
def noise_sweep(request: NoiseSweepRequest) -> SweepResponse:
    with solve_slot() as deadline:
        return _noise_sweep(request, deadline)


# ── /api/solve ────────────────────────────────────────────────────────────────

def _solve(request: SolveRequest, deadline) -> SolveResponse:
    n = len(request.nodes)
    edges = [tuple(e) for e in request.edges]
    costs = compute_costs(n, edges)
    max_cut = float(costs.max())

    qaoa = _qaoa_result(request, n, edges, costs, max_cut, deadline) if "qaoa" in request.algorithms else None
    classical_results = {
        algorithm: _classical_result(algorithm, request, n, edges, costs, max_cut)
        for algorithm in request.algorithms
        if algorithm != "qaoa"
    }
    return SolveResponse(
        graph=GraphInfo(nodes=request.nodes, edges=request.edges, max_cut=max_cut),
        qaoa=qaoa,
        classical=classical_results,
    )


def _run_qaoa(request: SolveRequest, n: int, edges: list, deadline) -> dict:
    """Run the ideal (noiseless) QAOA on the simulator the request asks for."""
    common = dict(n=n, edges=edges, p=request.p, restarts=request.restarts, seed=request.seed, deadline=deadline)
    if request.backend == "qiskit_aer":
        return run_qaoa_qiskit(**common, shots=request.shots)
    if request.backend == "pennylane":
        return run_qaoa_pennylane(**common)
    return run_qaoa(**common)


def _qaoa_result(request: SolveRequest, n, edges, costs, max_cut, deadline) -> QAOAResult:
    raw = _run_qaoa(request, n, edges, deadline)
    p = request.p
    fields = dict(
        expected_cut=float(raw["exp_cut"]),
        approximation_ratio=float(raw["ratio"]),
        optimal_bitstrings=[bitstr(z, n) for z in range(2 ** n) if costs[z] == max_cut],
        probabilities={bitstr(z, n): float(raw["probs"][z]) for z in range(2 ** n)},
        params={"gamma": [float(g) for g in raw["params"][:p]], "beta": [float(b) for b in raw["params"][p:]]},
        p=p,
        evaluations=int(raw["evals"]),
        time_seconds=float(raw["time"]),
    )
    if request.backend != "numpy":
        fields["backend"] = raw["backend"]
    if request.backend == "qiskit_aer":
        fields.update(shots=raw["shots"], counts=raw["counts"], circuit_qasm=raw["qasm"])
    if request.noise is not None:
        fields["noise"] = _noise_result(n, edges, costs, request.p, request.restarts, request.seed,
                                        request.noise, request.mitigation, request.objective, deadline)
    return QAOAResult(**fields)


def _classical_result(algorithm: str, request: SolveRequest, n, edges, costs, max_cut) -> ClassicalResult:
    run = {
        "brute_force": lambda: classical.brute_force(n, costs),
        "greedy": lambda: classical.greedy(n, edges, costs, request.seed),
        "local_search": lambda: classical.local_search(n, costs, request.restarts, request.seed),
        "random_sampling": lambda: classical.random_sampling(n, costs, 100, request.seed),
        "goemans_williamson": lambda: classical.goemans_williamson(n, edges, costs, request.seed),
    }[algorithm]
    raw = run()
    return ClassicalResult(
        cut=float(raw["cut"]),
        bitstring=bitstr(raw["z"], n),
        ratio=float(raw["cut"]) / max_cut if max_cut > 0 else 0.0,
        evaluations=int(raw["evals"]),
        time_seconds=float(raw["time"]),
    )


# ── Noise: optimize on the noisy simulator, then compare ideal, noisy and mitigated ──

def _optimize_noisy(n, edges, costs, p, restarts, seed, nc: NoiseConfig, oc: ObjectiveConfig | None,
                    p2=None, warm_start=None, deadline=None) -> dict:
    """Find angles on the noisy density-matrix simulator (or ideal, if nc.train_on says so)."""
    r01, r10 = nc.flip_probs
    return run_qaoa_noisy(
        n=n, edges=edges, costs=costs, p=p, restarts=restarts, seed=seed,
        p1=nc.p1, p2=nc.p2 if p2 is None else p2, r01=r01, r10=r10,
        shots=nc.shots, train_on=nc.train_on, shot_noise_in_optimizer=nc.shot_noise_in_optimizer,
        objective=oc.type if oc else "mean", alpha=oc.alpha if oc else 1.0,
        warm_start=warm_start, deadline=deadline,
    )


def _evaluate(params, n, edges, costs, p, nc: NoiseConfig, mc: MitigationConfig | None, p2=None,
              deadline=None) -> dict:
    """Run the same final angles ideal, noisy and mitigated. Probabilities, or ZNE results for the zne keys."""
    r01, r10 = nc.flip_probs
    p2 = nc.p2 if p2 is None else p2
    out = {
        "ideal": np.abs(qaoa_state(params, p, costs)) ** 2,
        "noisy": measured_probs(params, p, n, edges, nc.p1, p2, r01, r10),
    }
    if mc is not None and mc.readout:
        out["readout"] = readout_mitigate(out["noisy"], r01, r10, n)
    if mc is not None and mc.zne:
        zne_args = (params, p, n, edges, costs, nc.p1, p2, r01, r10, mc.zne_factors, mc.zne_method)
        out["zne"] = run_zne(*zne_args, deadline=deadline)
        if mc.readout:
            out["readout+zne"] = run_zne(*zne_args, readout_fix=True, deadline=deadline)
    return out


def _noise_result(n, edges, costs, p, restarts, seed, nc: NoiseConfig, mc: MitigationConfig | None,
                  oc: ObjectiveConfig | None, deadline=None) -> NoiseResult:
    max_cut = float(costs.max())
    optimal = costs == max_cut
    ratio = lambda value: value / max_cut if max_cut > 0 else 0.0
    as_dict = lambda probs: {bitstr(z, n): float(probs[z]) for z in range(2 ** n)}

    params = _optimize_noisy(n, edges, costs, p, restarts, seed, nc, oc, deadline=deadline)["params"]
    ev = _evaluate(params, n, edges, costs, p, nc, mc, deadline=deadline)

    def point(probs, sampled=False) -> NoisePoint:
        """One result; with nc.shots set, the noisy one is also measured shot by shot, as on hardware."""
        best_of_shots, most_frequent = None, int(np.argmax(probs))
        if sampled and nc.shots:
            counts = sample_counts(probs, nc.shots, seed)
            best_of_shots = float(costs[counts > 0].max())
            most_frequent = int(np.argmax(counts))
        expected = float(probs @ costs)
        return NoisePoint(
            expected_cut=expected, approximation_ratio=ratio(expected), p_optimal=float(probs[optimal].sum()),
            probabilities=as_dict(probs), most_frequent_bitstring=bitstr(most_frequent, n),
            best_of_shots=best_of_shots,
        )

    mitigated: list[MitigatedPoint] = []
    if "readout" in ev:
        probs = ev["readout"]
        expected = float(probs @ costs)
        mitigated.append(MitigatedPoint(
            name="readout", expected_cut=expected, approximation_ratio=ratio(expected),
            p_optimal=float(probs[optimal].sum()), probabilities=as_dict(probs), zne=None,
        ))
    # ZNE gives an expected cut, not a distribution: the probabilities shown are the ones it started from
    for name, base in (("zne", ev["noisy"]), ("readout+zne", ev.get("readout"))):
        if name not in ev:
            continue
        zne = ev[name]
        mitigated.append(MitigatedPoint(
            name=name, expected_cut=zne["extrapolated"], approximation_ratio=ratio(zne["extrapolated"]),
            p_optimal=None, probabilities=as_dict(base),
            zne=ZneDetail(factors=zne["factors"], values=zne["values"], method=zne["method"], fit=zne["fit"]),
        ))

    cvar_result = None
    if oc is not None and oc.type == "cvar":
        cvar_result = CvarResult(alpha=oc.alpha, value=cvar(ev["noisy"], costs, oc.alpha))

    n_edges = len(edges)
    return NoiseResult(
        # re-validate from a full dump so defaults count as set and survive exclude_unset
        model=NoiseConfig.model_validate(nc.model_dump()),
        random_guess_ratio=ratio(n_edges / 2),
        gate_counts=GateCount(h=n, rx=n * p, rzz=n_edges * p, cnot_equivalent=2 * n_edges * p),
        ideal=point(ev["ideal"]),
        noisy=point(ev["noisy"], sampled=True),
        mitigated=mitigated,
        cvar=cvar_result,
    )


# ── /api/noise-sweep ──────────────────────────────────────────────────────────

def _noise_sweep(request: NoiseSweepRequest, deadline) -> SweepResponse:
    n = len(request.nodes)
    edges = [tuple(e) for e in request.edges]
    costs = compute_costs(n, edges)
    max_cut = float(costs.max())
    nc, mc, oc = request.noise, request.mitigation, request.objective
    ratio = lambda value: value / max_cut if max_cut > 0 else 0.0

    points: list[SweepPoint] = []
    prev_params, prev_p = None, None
    for x in sorted(request.sweep.values):
        if request.sweep.kind == "p":
            # each depth starts from the best angles of the depth before (warm start)
            p, p2 = int(x), nc.p2
            warm = prev_params if prev_p is not None and prev_p < p else None
        else:
            p, p2, warm = 1, float(x), None
        params = _optimize_noisy(n, edges, costs, p, request.restarts, request.seed, nc, oc,
                                 p2=p2, warm_start=warm, deadline=deadline)["params"]
        prev_params, prev_p = params, p
        ev = _evaluate(params, n, edges, costs, p, nc, mc, p2=p2, deadline=deadline)
        points.append(SweepPoint(
            x=float(x),
            ideal=ratio(float(ev["ideal"] @ costs)),
            noisy=ratio(float(ev["noisy"] @ costs)),
            readout=ratio(float(ev["readout"] @ costs)) if "readout" in ev else None,
            zne=ratio(ev["zne"]["extrapolated"]) if "zne" in ev else None,
            readout_zne=ratio(ev["readout+zne"]["extrapolated"]) if "readout+zne" in ev else None,
        ))

    return SweepResponse(random_guess_ratio=ratio(len(edges) / 2), points=points)
