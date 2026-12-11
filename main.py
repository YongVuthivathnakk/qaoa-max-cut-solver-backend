"""FastAPI application for the QAOA Max-Cut solver.

The endpoints follow the API contract (models/request.py and models/response.py).
/api/solve runs the real solvers: QAOA on Qiskit Aer, PennyLane or NumPy, plus the classical baselines.
Still sample data (sample_data.py) until the next Backend 2 tasks: the noise part of /api/solve (B2.8) and
/api/noise-sweep (B2.9).
"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from limits import solve_slot
from models.request import NoiseSweepRequest, SolveRequest
from models.response import ClassicalResult, GraphInfo, QAOAResult, SolveResponse, SweepResponse
from sample_data import _sample_noise, sample_noise_sweep
from solvers import classical
from solvers.graph_utils import bitstr, compute_costs
from solvers.qaoa_pennylane import run_qaoa_pennylane
from solvers.qaoa_qiskit import run_qaoa_qiskit
from solvers.qaoa_solver import run_qaoa

app = FastAPI(title="QAOA Max-Cut Solver API", version="0.1.0")

# Lets the Next.js dev server (port 3000) call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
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
    return sample_noise_sweep(request)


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
        # Sample data until B2.8 connects the noisy simulation
        fields["noise"] = _sample_noise(request, n, edges, costs, max_cut, raw["probs"])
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
