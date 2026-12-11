"""Tests for the density-matrix noise model (solvers/noise_model.py)."""
import numpy as np

from solvers.noise_model import (
    H_GATE, apply_1q_unitary, apply_phase, apply_readout, confusion_matrix, depolarize_1q, depolarize_2q,
    edge_cut_indicator, rx_matrix, sample_counts,
)

X_GATE = np.array([[0, 1], [1, 0]], dtype=complex)
PAULIS = [np.eye(2), X_GATE, np.array([[0, -1j], [1j, 0]]), np.diag([1.0, -1.0])]  # I, X, Y, Z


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


# ── Depolarizing noise ───────────────────────────────────────────────────────
# Convention (same as Qiskit): with probability p the qubit(s) are replaced by a fully random state.

def test_zero_noise_changes_nothing():
    rho = random_rho(3, seed=5)
    assert np.array_equal(depolarize_1q(rho, 0.0, 1, 3), rho)
    assert np.array_equal(depolarize_2q(rho, 0.0, 0, 2, 3), rho)


def test_noise_keeps_a_valid_density_matrix():
    rho = random_rho(3, seed=6)
    for out in (depolarize_1q(rho, 0.3, 1, 3), depolarize_2q(rho, 0.3, 0, 2, 3)):
        assert np.isclose(np.trace(out), 1.0)                 # probabilities still add to 1
        assert np.allclose(out, out.conj().T)                 # still Hermitian
        assert np.linalg.eigvalsh(out).min() > -1e-12         # no negative probabilities


def test_full_one_qubit_noise_randomizes_only_that_qubit():
    # |00> with qubit 0 fully depolarized: states 00 and 01 each 1/2; qubit 1 stays 0.
    assert np.allclose(np.diag(depolarize_1q(ket0_rho(2), 1.0, 0, 2)).real, [0.5, 0.5, 0, 0])
    assert np.allclose(np.diag(depolarize_1q(ket0_rho(2), 1.0, 1, 2)).real, [0.5, 0, 0.5, 0])


def test_full_two_qubit_noise_randomizes_only_those_qubits():
    # |000> with qubits 0 and 2 fully depolarized: states with qubit 1 = 0 each get 1/4.
    probs = np.diag(depolarize_2q(ket0_rho(3), 1.0, 0, 2, 3)).real
    assert np.allclose(probs, [0.25, 0.25, 0, 0, 0.25, 0.25, 0, 0])


def test_one_qubit_noise_matches_pauli_formula():
    # (1 - p) rho + p/4 * sum over I, X, Y, Z of P rho P
    n, k, p = 3, 1, 0.3
    rho = random_rho(n, seed=7)
    ops = [full_operator(P, k, n) for P in PAULIS]
    expected = (1 - p) * rho + p / 4 * sum(op @ rho @ op.conj().T for op in ops)
    assert np.allclose(depolarize_1q(rho, p, k, n), expected)


def test_two_qubit_noise_matches_pauli_formula():
    # (1 - p) rho + p/16 * sum over all 16 two-qubit Paulis of P rho P
    n, i, j, p = 3, 0, 2, 0.3
    rho = random_rho(n, seed=8)
    ops = [full_operator(Pa, i, n) @ full_operator(Pb, j, n) for Pa in PAULIS for Pb in PAULIS]
    expected = (1 - p) * rho + p / 16 * sum(op @ rho @ op.conj().T for op in ops)
    assert np.allclose(depolarize_2q(rho, p, i, j, n), expected)


def test_two_qubit_noise_ignores_qubit_order():
    rho = random_rho(3, seed=9)
    assert np.allclose(depolarize_2q(rho, 0.3, 0, 2, 3), depolarize_2q(rho, 0.3, 2, 0, 3))


# ── Readout errors ───────────────────────────────────────────────────────────
# r01 = chance a true 0 is read as 1; r10 = chance a true 1 is read as 0.

def test_no_readout_error_changes_nothing():
    probs = np.random.default_rng(10).dirichlet(np.ones(8))
    assert np.array_equal(apply_readout(probs, 0.0, 0.0, 3), probs)


def test_readout_error_on_one_qubit():
    assert np.allclose(apply_readout(np.array([1.0, 0.0]), 0.1, 0.2, 1), [0.9, 0.1])  # true 0
    assert np.allclose(apply_readout(np.array([0.0, 1.0]), 0.1, 0.2, 1), [0.2, 0.8])  # true 1


def test_readout_error_hits_every_qubit_independently():
    # True state 00, each qubit misread as 1 with chance r.
    r = 0.1
    out = apply_readout(np.array([1.0, 0, 0, 0]), r, 0.0, 2)
    assert np.allclose(out, [(1 - r) ** 2, r * (1 - r), (1 - r) * r, r ** 2])


def test_readout_error_keeps_probabilities_valid():
    probs = np.random.default_rng(11).dirichlet(np.ones(8))
    out = apply_readout(probs, 0.05, 0.12, 3)
    assert np.isclose(out.sum(), 1.0)
    assert out.min() >= 0


def test_readout_error_matches_full_matrix():
    n = 3
    probs = np.random.default_rng(12).dirichlet(np.ones(2 ** n))
    M = confusion_matrix(0.05, 0.12)
    full = np.kron(np.kron(M, M), M)
    assert np.allclose(apply_readout(probs, 0.05, 0.12, n), full @ probs)


# ── Shot sampling ────────────────────────────────────────────────────────────

def test_sample_counts_adds_up_and_is_repeatable():
    probs = np.array([0.5, 0.25, 0.25, 0.0])
    counts = sample_counts(probs, 1000, seed=1)
    assert counts.sum() == 1000
    assert counts[3] == 0                                   # impossible state never appears
    assert np.array_equal(counts, sample_counts(probs, 1000, seed=1))
