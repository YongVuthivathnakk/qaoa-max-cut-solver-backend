"""Response models for the QAOA Max-Cut API."""
from typing import Optional
from pydantic import BaseModel
from models.request import NoiseConfig


class GraphInfo(BaseModel):
    nodes: list[int]
    edges: list[tuple[int, int]]
    max_cut: float


class GateCount(BaseModel):
    h: int
    rx: int
    rzz: int
    cnot_equivalent: int


class NoisePoint(BaseModel):
    expected_cut: float
    approximation_ratio: float
    p_optimal: float
    probabilities: dict[str, float]
    most_frequent_bitstring: str
    best_of_shots: Optional[float] = None


class ZneDetail(BaseModel):
    factors: list[int]
    values: list[float]
    method: str
    fit: list[float]


class MitigatedPoint(BaseModel):
    name: str
    expected_cut: float
    approximation_ratio: float
    p_optimal: Optional[float] = None
    probabilities: dict[str, float]
    zne: Optional[ZneDetail] = None


class CvarResult(BaseModel):
    alpha: float
    value: float


class NoiseResult(BaseModel):
    model: NoiseConfig
    random_guess_ratio: float
    gate_counts: GateCount
    ideal: NoisePoint
    noisy: NoisePoint
    mitigated: list[MitigatedPoint]
    cvar: Optional[CvarResult] = None


class QAOAResult(BaseModel):
    expected_cut: float
    approximation_ratio: float
    optimal_bitstrings: list[str]
    probabilities: dict[str, float]
    params: dict[str, list[float]]
    p: int
    evaluations: int
    time_seconds: float
    backend: Optional[str] = None
    shots: Optional[int] = None
    counts: Optional[dict[str, int]] = None
    circuit_qasm: Optional[str] = None
    noise: Optional[NoiseResult] = None


class ClassicalResult(BaseModel):
    cut: float
    bitstring: Optional[str]
    ratio: float
    evaluations: int
    time_seconds: float


class SolveResponse(BaseModel):
    graph: GraphInfo
    qaoa: Optional[QAOAResult]
    classical: dict[str, ClassicalResult]


class SweepPoint(BaseModel):
    x: float
    ideal: float
    noisy: float
    readout: Optional[float] = None
    zne: Optional[float] = None
    readout_zne: Optional[float] = None


class SweepResponse(BaseModel):
    random_guess_ratio: float
    points: list[SweepPoint]
