"""Classical Max-Cut solvers extracted from the QAOA notebook."""
import time
import numpy as np


def brute_force(n: int, costs: np.ndarray) -> dict:
    """Iterate all 2**n states and return the best cut."""
    t0 = time.time()
    z = int(np.argmax(costs))
    return dict(cut=float(costs[z]), z=z, evals=2 ** n, time=time.time() - t0)


def greedy(n: int, edges: list, costs: np.ndarray, seed: int = 0) -> dict:
    """Vertex-by-vertex greedy assignment."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    side = {}
    for v in order:
        gain = [0, 0]
        for s in (0, 1):
            gain[s] = sum(
                1 for u, w in edges
                if (u == v and w in side and side[w] != s)
                or (w == v and u in side and side[u] != s)
            )
        side[v] = int(np.argmax(gain))
    z = sum(side[i] << i for i in range(n))
    return dict(cut=float(costs[z]), z=z, evals=n, time=0.0)


def local_search(n: int, costs: np.ndarray, restarts: int = 5, seed: int = 0) -> dict:
    """1-flip local search with multiple restarts.

    IMPORTANT: tracks best_z alongside best_cut so callers can retrieve the bitstring.
    """
    rng = np.random.default_rng(seed)
    best_cut = -1.0
    best_z = 0
    evals = 0
    t0 = time.time()
    for _ in range(restarts):
        z = int(rng.integers(2 ** n))
        improved = True
        while improved:
            improved = False
            for i in range(n):
                zf = z ^ (1 << i)
                evals += 1
                if costs[zf] > costs[z]:
                    z = zf
                    improved = True
        # Update best, tracking both cut value AND the best z
        if costs[z] > best_cut:
            best_cut = float(costs[z])
            best_z = z
    return dict(cut=best_cut, z=best_z, evals=evals, time=time.time() - t0)


def random_sampling(n: int, costs: np.ndarray, shots: int = 100, seed: int = 0) -> dict:
    """Random sampling: draw `shots` random bitstrings and return the best.

    IMPORTANT: tracks best_z from sampled bitstrings.
    """
    t0 = time.time()
    rng = np.random.default_rng(seed)
    zs = rng.integers(2 ** n, size=shots)
    best_idx = int(np.argmax(costs[zs]))
    best_z = int(zs[best_idx])
    return dict(
        cut=float(costs[best_z]),
        z=best_z,
        evals=shots,
        time=time.time() - t0,
    )


def goemans_williamson(
    n: int,
    edges: list,
    costs: np.ndarray,
    seed: int = 0,
    rank: int = 4,
    iters: int = 2000,
    rounds: int = 50,
) -> dict:
    """SDP relaxation via low-rank (Burer-Monteiro) gradient ascent + random hyperplane rounding."""
    t0 = time.time()
    rng = np.random.default_rng(seed)
    V = rng.normal(size=(n, rank))
    V /= np.linalg.norm(V, axis=1, keepdims=True)

    A = np.zeros((n, n))
    for i, j in edges:
        A[i, j] = A[j, i] = 1

    for _ in range(iters):
        V -= 0.05 * (A @ V)  # minimise sum_{ij} v_i . v_j (== maximise sum 0.5(1 - v_i.v_j))
        norms = np.linalg.norm(V, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        V /= norms

    best_cut_val = -1.0
    best_z = 0
    for _ in range(rounds):
        r = rng.normal(size=rank)
        z = sum(int(V[i] @ r > 0) << i for i in range(n))
        if costs[z] > best_cut_val:
            best_cut_val = float(costs[z])
            best_z = z

    return dict(
        cut=best_cut_val,
        z=best_z,
        evals=rounds,
        time=time.time() - t0,
    )
