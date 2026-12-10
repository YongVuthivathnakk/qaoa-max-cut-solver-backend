"""Tests for error mitigation (solvers/mitigation.py)."""
import numpy as np
import pytest

from solvers.graph_utils import compute_costs
from solvers.mitigation import readout_mitigate, readout_unmix, run_zne, zne_extrapolate
from solvers.noise_model import apply_readout
from solvers.qaoa_density import measured_probs

K4 = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
K4_PARAMS = np.array([0.49, 0.28])  # good p=1 angles for K4 (expected cut ~3.7)


# ── Readout correction ───────────────────────────────────────────────────────

def test_unmix_undoes_readout_error_exactly():
    probs = np.random.default_rng(20).dirichlet(np.ones(8))
    noisy = apply_readout(probs, 0.05, 0.12, 3)
    assert np.allclose(readout_unmix(noisy, 0.05, 0.12, 3), probs)


def test_mitigate_recovers_the_original_probabilities():
    probs = np.random.default_rng(21).dirichlet(np.ones(8))
    noisy = apply_readout(probs, 0.05, 0.12, 3)
    assert np.allclose(readout_mitigate(noisy, 0.05, 0.12, 3), probs)


def test_mitigate_removes_negative_probabilities():
    # Seeing only "00" is impossible with a 10% misread rate; plain unmixing then gives negatives.
    measured = np.array([1.0, 0.0, 0.0, 0.0])
    assert readout_unmix(measured, 0.1, 0.0, 2).min() < 0
    fixed = readout_mitigate(measured, 0.1, 0.0, 2)
    assert fixed.min() >= 0
    assert np.isclose(fixed.sum(), 1.0)


def test_mitigation_restores_the_qaoa_result():
    # Readout error only: correcting it gives back the noiseless distribution and expected cut.
    costs = compute_costs(4, K4)
    clean = measured_probs(K4_PARAMS, 1, 4, K4, 0.0, 0.0, 0.0, 0.0)
    noisy = measured_probs(K4_PARAMS, 1, 4, K4, 0.0, 0.0, 0.04, 0.08)
    fixed = readout_mitigate(noisy, 0.04, 0.08, 4)
    assert noisy @ costs < clean @ costs
    assert fixed @ costs == pytest.approx(clean @ costs)


def test_mitigation_fixes_readout_but_not_gate_noise():
    # With gate noise too, correction removes the readout part only.
    gate_only = measured_probs(K4_PARAMS, 1, 4, K4, 0.01, 0.02, 0.0, 0.0)
    both = measured_probs(K4_PARAMS, 1, 4, K4, 0.01, 0.02, 0.04, 0.08)
    assert np.allclose(readout_mitigate(both, 0.04, 0.08, 4), gate_only)


# ── Zero-noise extrapolation (ZNE) ───────────────────────────────────────────
# Measure at noise scale 1, 3, 5 (gate folding), fit a curve, read it off at scale 0.

FACTORS = [1, 3, 5]


def test_linear_fit_on_a_straight_line_is_exact():
    values = [3.5 - 0.1 * s for s in FACTORS]
    fit, value = zne_extrapolate(FACTORS, values, "linear")
    assert value == pytest.approx(3.5)
    assert fit == pytest.approx([-0.1, 3.5])  # slope, then value at zero


def test_richardson_fit_on_a_curve_is_exact():
    values = [3.5 - 0.1 * s + 0.01 * s ** 2 for s in FACTORS]
    assert zne_extrapolate(FACTORS, values, "richardson")[1] == pytest.approx(3.5)


def test_exponential_fit_on_exponential_decay_is_exact():
    values = [3.5 * np.exp(-0.2 * s) for s in FACTORS]
    assert zne_extrapolate(FACTORS, values, "exponential")[1] == pytest.approx(3.5)


def k4_zne(p1=0.0, p2=0.0, r01=0.0, r10=0.0, method="linear", readout_fix=False, deadline=None):
    costs = compute_costs(4, K4)
    return run_zne(K4_PARAMS, 1, 4, K4, costs, p1, p2, r01, r10, FACTORS, method,
                   readout_fix=readout_fix, deadline=deadline)


def k4_clean_cut():
    return float(measured_probs(K4_PARAMS, 1, 4, K4, 0.0, 0.0, 0.0, 0.0) @ compute_costs(4, K4))


def test_run_zne_reports_every_step():
    result = k4_zne(p1=0.01, p2=0.02)
    assert set(result) == {"factors", "values", "method", "fit", "extrapolated"}
    assert result["factors"] == FACTORS and len(result["values"]) == 3
    assert result["values"][0] > result["values"][1] > result["values"][2]  # more folds, more noise


def test_zne_without_noise_returns_the_clean_value():
    result = k4_zne()
    assert result["values"] == pytest.approx([k4_clean_cut()] * 3)
    assert result["extrapolated"] == pytest.approx(k4_clean_cut())


@pytest.mark.parametrize("method", ["linear", "richardson", "exponential"])
def test_zne_gets_closer_to_the_noiseless_cut(method):
    result = k4_zne(p1=0.01, p2=0.02, method=method)
    raw = result["values"][0]                               # scale 1 = the ordinary noisy run
    assert abs(result["extrapolated"] - k4_clean_cut()) < abs(raw - k4_clean_cut())


def test_zne_with_readout_fix_handles_both_kinds_of_noise():
    noise = dict(p1=0.01, p2=0.02, r01=0.04, r10=0.08)
    without_fix = k4_zne(**noise)["extrapolated"]
    with_fix = k4_zne(**noise, readout_fix=True)["extrapolated"]
    assert abs(with_fix - k4_clean_cut()) < abs(without_fix - k4_clean_cut())


def test_deadline_stops_zne():
    class Expired(Exception):
        pass

    class ExpiredDeadline:
        def check(self):
            raise Expired

    with pytest.raises(Expired):
        k4_zne(p1=0.01, p2=0.02, deadline=ExpiredDeadline())
