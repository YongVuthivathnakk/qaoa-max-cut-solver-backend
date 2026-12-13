"""FastAPI application for the QAOA Max-Cut solver.

The endpoints follow the API contract (models/request.py and models/response.py) and run the real solvers
(solve_service.py). Each solve takes one of the limited solve slots: 503 when all are busy, 504 when it runs past
the time limit (limits.py).
"""
import os

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

import solve_service
from limits import solve_slot
from models.request import NoiseSweepRequest, SolveRequest
from models.response import SolveResponse, SweepResponse

app = FastAPI(title="QAOA Max-Cut Solver API", version="0.1.0")

# Frontends that may call this API from a browser: a comma-separated list of exact origins (scheme + host, no
# trailing slash), e.g. ALLOWED_ORIGINS="https://qaoa-max-cut-solver-frontend.vercel.app,http://localhost:3000".
ALLOWED_ORIGINS = [
    origin.strip().rstrip("/")
    for origin in os.environ.get("ALLOWED_ORIGINS", "http://localhost:3000").split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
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
