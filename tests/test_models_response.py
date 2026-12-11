"""Tests for the API response models (models/response.py): realistic responses validate, broken ones don't."""
import pytest
from pydantic import ValidationError

from models.response import QAOAResult, SolveResponse, SweepResponse

K4_EDGES = [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]]
BITSTRINGS = [format(z, "04b") for z in range(16)]
UNIFORM = {b: 1 / 16 for b in BITSTRINGS}


def qaoa_fields(**overrides):
    fields = dict(
        expected_cut=3.6975, approximation_ratio=0.9244,
        optimal_bitstrings=["0011", "0101", "0110", "1001", "1010", "1100"],
        probabilities=UNIFORM, params={"gamma": [0.49], "beta": [0.28]},
        p=1, evaluations=210, time_seconds=0.14,
    )
    return {**fields, **overrides}


def noise_result():
    point = dict(expected_cut=3.5, approximation_ratio=0.875, p_optimal=0.6,
                 probabilities=UNIFORM, most_frequent_bitstring="0101")
    return dict(
        model={"p1": 0.01, "p2": 0.02, "readout": 0.02},
        random_guess_ratio=0.75,
        gate_counts={"h": 4, "rx": 4, "rzz": 6, "cnot_equivalent": 12},
        ideal=point, noisy={**point, "best_of_shots": 4.0},
        mitigated=[
            {"name": "readout", "expected_cut": 3.6, "approximation_ratio": 0.9, "p_optimal": 0.65,
             "probabilities": UNIFORM},
            {"name": "zne", "expected_cut": 3.68, "approximation_ratio": 0.92, "probabilities": UNIFORM,
             "zne": {"factors": [1, 3, 5], "values": [3.5, 3.2, 2.9], "method": "linear", "fit": [-0.15, 3.65]}},
        ],
        cvar={"alpha": 0.25, "value": 4.0},
    )


def solve_response(qaoa):
    return {
        "graph": {"nodes": [0, 1, 2, 3], "edges": K4_EDGES, "max_cut": 4.0},
        "qaoa": qaoa,
        "classical": {
            "goemans_williamson": {"cut": 4.0, "bitstring": "0101", "ratio": 1.0, "evaluations": 50,
                                   "time_seconds": 0.02},
        },
    }


# ── /api/solve ───────────────────────────────────────────────────────────────

@pytest.mark.parametrize("backend_extras", [
    {},                                                                                  # numpy: no extras
    {"backend": "pennylane"},
    {"backend": "qiskit_aer", "shots": 1024, "counts": {"0101": 180, "1010": 170}, "circuit_qasm": "OPENQASM 2.0;"},
], ids=["numpy", "pennylane", "qiskit_aer"])
def test_noiseless_solve_response_validates(backend_extras):
    response = SolveResponse.model_validate(solve_response(qaoa_fields(**backend_extras)))
    assert response.qaoa.expected_cut == 3.6975
    assert response.classical["goemans_williamson"].cut == 4.0


def test_noisy_solve_response_validates():
    response = SolveResponse.model_validate(solve_response(qaoa_fields(noise=noise_result())))
    noise = response.qaoa.noise
    assert noise.model.flip_probs == (0.02, 0.02)
    assert [m.name for m in noise.mitigated] == ["readout", "zne"]
    assert noise.mitigated[1].zne.factors == [1, 3, 5]


def test_classical_only_response_has_no_qaoa():
    assert SolveResponse.model_validate(solve_response(None)).qaoa is None


def test_response_survives_a_json_round_trip():
    original = SolveResponse.model_validate(solve_response(qaoa_fields(noise=noise_result())))
    assert SolveResponse.model_validate_json(original.model_dump_json()) == original


def test_missing_required_field_is_rejected():
    fields = qaoa_fields()
    del fields["expected_cut"]
    with pytest.raises(ValidationError, match="expected_cut"):
        QAOAResult.model_validate(fields)


# ── /api/noise-sweep ─────────────────────────────────────────────────────────

def test_sweep_response_validates():
    response = SweepResponse.model_validate({
        "random_guess_ratio": 0.75,
        "points": [
            {"x": 1, "ideal": 0.92, "noisy": 0.88},                                           # no mitigation
            {"x": 2, "ideal": 0.96, "noisy": 0.85, "readout": 0.88, "zne": 0.93, "readout_zne": 0.95},
        ],
    })
    assert [pt.x for pt in response.points] == [1.0, 2.0]
    assert response.points[0].zne is None
