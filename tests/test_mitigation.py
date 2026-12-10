"""Tests for error mitigation (solvers/mitigation.py)."""
import numpy as np
import pytest

from solvers.graph_utils import compute_costs
from solvers.mitigation import readout_mitigate, readout_unmix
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
