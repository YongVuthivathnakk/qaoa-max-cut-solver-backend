"""Tests for the density-matrix noise model (solvers/noise_model.py)."""
import numpy as np

from solvers.noise_model import H_GATE, apply_1q_unitary, apply_phase, edge_cut_indicator, rx_matrix

X_GATE = np.array([[0, 1], [1, 0]], dtype=complex)


def ket0_rho(n):
    """Density matrix of |0...0> on n qubits."""
    rho = np.zeros((2 ** n, 2 ** n), dtype=complex)
    rho[0, 0] = 1.0
    return rho


def random_rho(n, seed):
    """A random valid density matrix (Hermitian, positive, trace 1)."""
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(2 ** n, 2 ** n)) + 1j * rng.normal(size=(2 ** n, 2 ** n))
    rho = a @ a.conj().T
    return rho / np.trace(rho)


def full_operator(U, k, n):
    """U acting on qubit k of n, as a 2**n x 2**n matrix (qubit 0 = rightmost in the kron)."""
    op = np.array([[1.0]])
    for q in reversed(range(n)):
        op = np.kron(op, U if q == k else np.eye(2))
    return op


# ── Gates ────────────────────────────────────────────────────────────────────

def test_rx_matrix_matches_definition():
    theta = 0.8
    expected = np.cos(theta / 2) * np.eye(2) - 1j * np.sin(theta / 2) * X_GATE  # exp(-i theta X / 2)
    assert np.allclose(rx_matrix(theta), expected)
    assert np.allclose(rx_matrix(np.pi), -1j * X_GATE)


def test_hadamard_on_zero_gives_plus_state():
    rho = apply_1q_unitary(ket0_rho(1), H_GATE, 0, 1)
    assert np.allclose(rho, np.full((2, 2), 0.5))  # |+><+|


def test_hadamard_on_every_qubit_gives_uniform_superposition():
    n = 3
    rho = ket0_rho(n)
    for k in range(n):
        rho = apply_1q_unitary(rho, H_GATE, k, n)
    assert np.allclose(rho, np.full((2 ** n, 2 ** n), 1 / 2 ** n))


def test_gate_acts_on_the_right_qubit():
    # Flipping qubit 0 of |00> gives basis state 1; flipping qubit 1 gives basis state 2.
    assert np.isclose(apply_1q_unitary(ket0_rho(2), X_GATE, 0, 2)[1, 1], 1.0)
    assert np.isclose(apply_1q_unitary(ket0_rho(2), X_GATE, 1, 2)[2, 2], 1.0)


def test_one_qubit_gate_matches_full_matrix():
    n = 3
    rho = random_rho(n, seed=3)
    U = rx_matrix(1.1)
    for k in range(n):
        op = full_operator(U, k, n)
        assert np.allclose(apply_1q_unitary(rho, U, k, n), op @ rho @ op.conj().T)


def test_edge_cut_indicator_marks_cut_edges():
    # Two nodes: basis states 01 and 10 cut the edge, 00 and 11 don't.
    assert np.array_equal(edge_cut_indicator(0, 1, 2), [0, 1, 1, 0])


def test_phase_gate_matches_full_matrix():
    n, gamma = 3, 0.6
    rho = random_rho(n, seed=4)
    phase = np.exp(-1j * gamma * edge_cut_indicator(0, 2, n))
    D = np.diag(phase)
    assert np.allclose(apply_phase(rho, phase), D @ rho @ D.conj().T)
