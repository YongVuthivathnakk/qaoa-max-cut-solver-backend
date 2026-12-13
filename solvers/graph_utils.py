"""Graph utility functions for Max-Cut."""
import numpy as np


def bits(z: int, n: int) -> np.ndarray:
    """Decode basis state z to bit array (little-endian, qubit 0 at index 0)."""
    return np.array([(z >> i) & 1 for i in range(n)], dtype=int)


def cut_value(z: int, edges: list) -> int:
    """Compute the cut value for basis state z given the edge list."""
    b = bits(z, max(max(e) for e in edges) + 1 if edges else 0)
    return int(sum(b[i] != b[j] for i, j in edges))


def bitstr(z: int, n: int) -> str:
    """Format z as an n-bit string with qubit 0 on the right (Qiskit style: q_{n-1}...q_1 q_0)."""
    return format(z, f"0{n}b")


def compute_costs(n: int, edges: list) -> np.ndarray:
    """Compute cost (cut value) for all 2**n basis states. Returns array of shape (2**n,)."""
    costs = np.zeros(2 ** n, dtype=float)
    for z in range(2 ** n):
        b = [(z >> i) & 1 for i in range(n)]
        costs[z] = sum(b[i] != b[j] for i, j in edges)
    return costs
