"""Request models for the QAOA Max-Cut API."""
from typing import Literal, Optional
from pydantic import BaseModel, Field, model_validator

MAX_NODES = 12
MAX_EDGES = MAX_NODES * (MAX_NODES - 1) // 2
MAX_SEED = 2**32 - 1

VALID_ALGORITHMS = {
    "qaoa",
    "brute_force",
    "greedy",
    "local_search",
    "random_sampling",
    "goemans_williamson",
}


def check_graph(nodes: list[int], edges: list[tuple[int, int]]) -> None:
    """Nodes must be exactly 0..n-1; edges must join two different existing nodes, each pair once."""
    n = len(nodes)
    if sorted(nodes) != list(range(n)):
        raise ValueError(f"nodes must be the integers 0 to {n - 1}, each once")
    seen = set()
    for u, v in edges:
        if not (0 <= u < n and 0 <= v < n):
            raise ValueError(f"edge ({u}, {v}) uses a node that is not in nodes")
        if u == v:
            raise ValueError(f"edge ({u}, {v}) is a self-loop")
        key = (min(u, v), max(u, v))
        if key in seen:
            raise ValueError(f"edge ({u}, {v}) appears more than once")
        seen.add(key)


class NoiseConfig(BaseModel):
    p1: float = Field(..., ge=0.0, le=0.05, description="1-qubit depolarizing prob")
    p2: float = Field(..., ge=0.0, le=0.2, description="2-qubit depolarizing prob per RZZ")
    readout: float = Field(..., ge=0.0, lt=0.5, description="Symmetric bit-flip readout prob")
    r01: Optional[float] = Field(None, ge=0.0, lt=0.5, description="P(read 1 | 0); overrides readout")
    r10: Optional[float] = Field(None, ge=0.0, lt=0.5, description="P(read 0 | 1); overrides readout")
    shots: Optional[int] = Field(None, ge=100, le=100_000, description="None = exact probs")
    train_on: Literal["noisy", "ideal"] = "noisy"
    shot_noise_in_optimizer: bool = False

    @property
    def flip_probs(self) -> tuple[float, float]:
        r01 = self.readout if self.r01 is None else self.r01
        r10 = self.readout if self.r10 is None else self.r10
        return r01, r10

    @model_validator(mode="after")
    def validate_readout(self) -> "NoiseConfig":
        r01, r10 = self.flip_probs
        if r01 + r10 >= 1:
            raise ValueError("r01 + r10 must be < 1 (confusion matrix must be invertible)")
        return self


class MitigationConfig(BaseModel):
    readout: bool = False
    zne: bool = False
    zne_factors: list[int] = Field(default=[1, 3, 5], min_length=2, max_length=5)
    zne_method: Literal["linear", "richardson", "exponential"] = "richardson"

    @model_validator(mode="after")
    def validate_factors(self) -> "MitigationConfig":
        f = self.zne_factors
        if any(s < 1 or s % 2 == 0 or s > 9 for s in f) or len(set(f)) != len(f):
            raise ValueError("zne_factors must be distinct odd integers between 1 and 9")
        return self


class ObjectiveConfig(BaseModel):
    type: Literal["mean", "cvar"] = "mean"
    alpha: float = Field(default=1.0, gt=0.0, le=1.0)


class SweepConfig(BaseModel):
    kind: Literal["p", "p2"]
    values: list[float] = Field(..., min_length=1, max_length=8)


class SolveRequest(BaseModel):
    nodes: list[int] = Field(..., min_length=2, max_length=MAX_NODES)
    edges: list[tuple[int, int]] = Field(..., min_length=1, max_length=MAX_EDGES)
    p: int = Field(default=1, ge=1, le=3)
    restarts: int = Field(default=10, ge=1, le=20)
    seed: int = Field(default=42, ge=0, le=MAX_SEED)
    algorithms: list[str] = Field(
        default=["qaoa", "brute_force", "greedy", "local_search"]
    )
    backend: Literal["qiskit_aer", "pennylane", "numpy"] = Field(
        default="qiskit_aer",
        description="Where the ideal QAOA circuit runs: Qiskit Aer or PennyLane quantum simulator, or the NumPy statevector",
    )
    shots: int = Field(default=1024, ge=100, le=100_000, description="Measurement shots for the qiskit_aer backend")
    noise: Optional[NoiseConfig] = None
    mitigation: Optional[MitigationConfig] = None
    objective: Optional[ObjectiveConfig] = None

    @model_validator(mode="after")
    def validate_graph(self) -> "SolveRequest":
        check_graph(self.nodes, self.edges)
        return self

    @model_validator(mode="after")
    def validate_algorithms(self) -> "SolveRequest":
        invalid = set(self.algorithms) - VALID_ALGORITHMS
        if invalid:
            raise ValueError(f"Unknown algorithms: {invalid}")
        return self

    @model_validator(mode="after")
    def validate_noise_constraints(self) -> "SolveRequest":
        if self.noise is not None:
            if len(self.nodes) > 8:
                raise ValueError("Noise simulation requires n ≤ 8")
            if self.restarts > 10:
                raise ValueError("Noise simulation requires restarts ≤ 10")
        if self.mitigation is not None and self.noise is None:
            raise ValueError("mitigation requires noise to be set")
        return self


class NoiseSweepRequest(BaseModel):
    nodes: list[int] = Field(..., min_length=2, max_length=MAX_NODES)
    edges: list[tuple[int, int]] = Field(..., min_length=1, max_length=MAX_EDGES)
    noise: NoiseConfig
    mitigation: Optional[MitigationConfig] = None
    objective: Optional[ObjectiveConfig] = None
    restarts: int = Field(default=3, ge=1, le=5)
    seed: int = Field(default=42, ge=0, le=MAX_SEED)
    sweep: SweepConfig

    @model_validator(mode="after")
    def validate_sweep_constraints(self) -> "NoiseSweepRequest":
        check_graph(self.nodes, self.edges)
        if len(self.nodes) > 6:
            raise ValueError("Noise sweep requires n ≤ 6")
        if self.sweep.kind == "p":
            if any(v not in (1, 2, 3) for v in self.sweep.values):
                raise ValueError("p sweep values must be 1, 2, or 3")
        elif any(not 0.0 <= v <= 0.2 for v in self.sweep.values):
            raise ValueError("p2 sweep values must be in [0, 0.2]")
        return self
