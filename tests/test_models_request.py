"""Tests for the API request models (models/request.py): good requests pass, bad ones are rejected."""
import pytest
from pydantic import ValidationError

from models.request import MAX_NODES, MitigationConfig, NoiseConfig, NoiseSweepRequest, SolveRequest

K4 = {"nodes": [0, 1, 2, 3], "edges": [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]]}
NOISE = {"p1": 0.01, "p2": 0.02, "readout": 0.02}


def solve(**overrides):
    return SolveRequest(**{**K4, **overrides})


# ── A good request ───────────────────────────────────────────────────────────

def test_minimal_request_gets_defaults():
    req = solve()
    assert (req.p, req.restarts, req.seed, req.backend, req.shots) == (1, 10, 42, "qiskit_aer", 1024)
    assert req.noise is None and req.mitigation is None


@pytest.mark.parametrize("backend", ["qiskit_aer", "pennylane", "numpy"])
def test_all_three_simulators_are_accepted(backend):
    assert solve(backend=backend).backend == backend


def test_unknown_simulator_is_rejected():
    with pytest.raises(ValidationError):
        solve(backend="cirq")


# ── The graph ────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("graph, message", [
    ({"nodes": [0, 1, 3], "edges": [[0, 1]]}, "nodes must be the integers"),         # gap in node numbers
    ({"nodes": [0, 1, 2], "edges": [[0, 5]]}, "not in nodes"),                       # edge to a missing node
    ({"nodes": [0, 1, 2], "edges": [[1, 1]]}, "self-loop"),                          # edge to itself
    ({"nodes": [0, 1, 2], "edges": [[0, 1], [1, 0]]}, "more than once"),             # same edge twice
])
def test_bad_graphs_are_rejected_with_a_clear_message(graph, message):
    with pytest.raises(ValidationError, match=message):
        SolveRequest(**graph)


def test_graph_size_limits():
    with pytest.raises(ValidationError):
        SolveRequest(nodes=[0], edges=[[0, 0]])                                      # fewer than 2 nodes
    with pytest.raises(ValidationError):
        SolveRequest(nodes=list(range(MAX_NODES + 1)), edges=[[0, 1]])               # more than 12 nodes
    with pytest.raises(ValidationError):
        SolveRequest(nodes=[0, 1], edges=[])                                          # no edges


# ── Settings ranges ──────────────────────────────────────────────────────────

@pytest.mark.parametrize("field, value", [("p", 0), ("p", 4), ("restarts", 0), ("restarts", 21),
                                          ("seed", -1), ("shots", 50)])
def test_out_of_range_settings_are_rejected(field, value):
    with pytest.raises(ValidationError):
        solve(**{field: value})


def test_unknown_algorithm_is_rejected():
    with pytest.raises(ValidationError, match="Unknown algorithms"):
        solve(algorithms=["qaoa", "magic"])


# ── Noise and mitigation ─────────────────────────────────────────────────────

def test_noise_rules():
    assert solve(noise=NOISE).noise.p1 == 0.01
    with pytest.raises(ValidationError, match="n ≤ 8"):
        SolveRequest(nodes=list(range(9)), edges=[[0, 1]], noise=NOISE)              # too big for noise
    with pytest.raises(ValidationError, match="restarts ≤ 10"):
        solve(noise=NOISE, restarts=11)
    with pytest.raises(ValidationError, match="requires noise"):
        solve(mitigation={"readout": True})                                           # mitigation without noise


def test_readout_flip_probabilities():
    assert NoiseConfig(**NOISE).flip_probs == (0.02, 0.02)                            # symmetric by default
    assert NoiseConfig(**NOISE, r01=0.01, r10=0.04).flip_probs == (0.01, 0.04)        # separate values override
    for bad in ({"readout": 0.5}, {"r01": 0.5}, {"r10": 0.6}):                       # each must stay below 0.5
        with pytest.raises(ValidationError, match="less than 0.5"):
            NoiseConfig(**{**NOISE, **bad})


@pytest.mark.parametrize("factors", [[1, 2, 3], [1, 1, 3], [1, 11]])
def test_zne_factors_must_be_distinct_odd_numbers_up_to_9(factors):
    with pytest.raises(ValidationError):
        MitigationConfig(zne=True, zne_factors=factors)


# ── Noise sweep ──────────────────────────────────────────────────────────────

def test_noise_sweep_rules():
    sweep = NoiseSweepRequest(**K4, noise=NOISE, sweep={"kind": "p", "values": [1, 2, 3]})
    assert sweep.sweep.values == [1, 2, 3]
    with pytest.raises(ValidationError, match="1, 2, or 3"):
        NoiseSweepRequest(**K4, noise=NOISE, sweep={"kind": "p", "values": [4]})
    with pytest.raises(ValidationError, match=r"\[0, 0.2\]"):
        NoiseSweepRequest(**K4, noise=NOISE, sweep={"kind": "p2", "values": [0.5]})
    with pytest.raises(ValidationError, match="n ≤ 6"):
        NoiseSweepRequest(nodes=list(range(7)), edges=[[0, 1]], noise=NOISE, sweep={"kind": "p", "values": [1]})
