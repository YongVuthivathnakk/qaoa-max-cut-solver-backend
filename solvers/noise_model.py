"""Density-matrix gates and noise channels for QAOA.

rho has shape (2**n, 2**n). Little-endian: bit i of the basis index is node i, so when
the index is reshaped C-order, node i sits at axis n-1-i. All per-qubit ops below
reshape so that node k's bit is an explicit axis of size 2.
"""
import numpy as np

H_GATE = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)


def rx_matrix(theta: float) -> np.ndarray:
    """RX(theta) = exp(-i theta X / 2)."""
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    return np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)


def _split_1q(k: int, n: int) -> tuple[int, int]:
    return 2 ** (n - 1 - k), 2 ** k


def apply_1q_unitary(rho: np.ndarray, U: np.ndarray, k: int, n: int) -> np.ndarray:
    """rho -> U_k rho U_k^dagger."""
    A, B = _split_1q(k, n)
    t = rho.reshape(A, 2, B, A, 2, B)
    t = np.einsum("xs,asbctd->axbctd", U, t)
    t = np.einsum("yt,asbctd->asbcyd", U.conj(), t)
    return t.reshape(rho.shape)


def edge_cut_indicator(i: int, j: int, n: int) -> np.ndarray:
    """c_e[z] = 1 if bit_i(z) != bit_j(z)."""
    z = np.arange(2 ** n)
    return (((z >> i) ^ (z >> j)) & 1).astype(float)


def apply_phase(rho: np.ndarray, phase: np.ndarray) -> np.ndarray:
    """Diagonal unitary D = diag(phase): rho -> D rho D^dagger."""
    return phase[:, None] * rho * phase.conj()[None, :]


def depolarize_1q(rho: np.ndarray, p: float, k: int, n: int) -> np.ndarray:
    """rho -> (1-p) rho + p (I/2 tensor tr_k rho)."""
    if p == 0.0:
        return rho
    A, B = _split_1q(k, n)
    t = rho.reshape(A, 2, B, A, 2, B)
    reduced = t[:, 0, :, :, 0, :] + t[:, 1, :, :, 1, :]
    mixed = np.zeros_like(t)
    mixed[:, 0, :, :, 0, :] = reduced / 2
    mixed[:, 1, :, :, 1, :] = reduced / 2
    return (1 - p) * rho + p * mixed.reshape(rho.shape)


def depolarize_2q(rho: np.ndarray, p: float, i: int, j: int, n: int) -> np.ndarray:
    """rho -> (1-p) rho + p (I/4 tensor tr_{i,j} rho)."""
    if p == 0.0:
        return rho
    lo, hi = min(i, j), max(i, j)
    A, B, C = 2 ** (n - 1 - hi), 2 ** (hi - lo - 1), 2 ** lo
    t = rho.reshape(A, 2, B, 2, C, A, 2, B, 2, C)
    reduced = sum(t[:, s, :, u, :, :, s, :, u, :] for s in (0, 1) for u in (0, 1))
    mixed = np.zeros_like(t)
    for s in (0, 1):
        for u in (0, 1):
            mixed[:, s, :, u, :, :, s, :, u, :] = reduced / 4
    return (1 - p) * rho + p * mixed.reshape(rho.shape)


# ── Readout ──────────────────────────────────────────────────────────────────

def confusion_matrix(r01: float, r10: float) -> np.ndarray:
    """M[measured, true]; r01 = P(read 1 | true 0), r10 = P(read 0 | true 1)."""
    return np.array([[1 - r01, r10], [r01, 1 - r10]])


def apply_per_qubit(probs: np.ndarray, M: np.ndarray, n: int) -> np.ndarray:
    """Apply a 2x2 matrix to every qubit of a length-2**n distribution (tensor-wise)."""
    out = probs.astype(float)
    for k in range(n):
        A, B = _split_1q(k, n)
        out = np.einsum("xs,asb->axb", M, out.reshape(A, 2, B)).reshape(-1)
    return out


def apply_readout(probs: np.ndarray, r01: float, r10: float, n: int) -> np.ndarray:
    if r01 == 0.0 and r10 == 0.0:
        return probs
    return apply_per_qubit(probs, confusion_matrix(r01, r10), n)


def sample_counts(probs: np.ndarray, shots: int, seed: int) -> np.ndarray:
    """Multinomial sample of the final distribution; returns counts per basis state."""
    p = np.clip(probs, 0, None)
    return np.random.default_rng(seed).multinomial(shots, p / p.sum())
