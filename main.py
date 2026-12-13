"""FastAPI application for the QAOA Max-Cut solver.

The endpoints follow the API contract (models/request.py and models/response.py) and run the real solvers
(solve_service.py). Each solve takes one of the limited solve slots: 503 when all are busy, 504 when it runs past
the time limit (limits.py).
"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

import solve_service
from limits import solve_slot
from models.request import NoiseSweepRequest, SolveRequest
from models.response import SolveResponse, SweepResponse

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
    with solve_slot() as deadline:
        return solve_service.solve(request, deadline)


@app.post("/api/noise-sweep", response_model=SweepResponse)
def noise_sweep(request: NoiseSweepRequest) -> SweepResponse:
    with solve_slot() as deadline:
        return solve_service.noise_sweep(request, deadline)
