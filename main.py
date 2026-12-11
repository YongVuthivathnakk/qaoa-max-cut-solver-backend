"""FastAPI application for the QAOA Max-Cut solver.

The endpoints follow the API contract (models/request.py and models/response.py). For now /api/solve and
/api/noise-sweep return sample data (sample_data.py) so the frontend can be built against the real shapes;
Part B of the Backend 2 plan connects the real solvers.
"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from models.request import NoiseSweepRequest, SolveRequest
from models.response import SolveResponse, SweepResponse
from sample_data import sample_noise_sweep, sample_solve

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
    return sample_solve(request)


@app.post("/api/noise-sweep", response_model=SweepResponse)
def noise_sweep(request: NoiseSweepRequest) -> SweepResponse:
    return sample_noise_sweep(request)
