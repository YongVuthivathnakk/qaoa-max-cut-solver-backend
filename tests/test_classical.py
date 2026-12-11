"""Correctness tests for the classical Max-Cut baselines (solvers/classical.py)."""
import numpy as np
import pytest

from solvers import classical
from solvers.graph_utils import compute_costs

K4 = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
CYCLE4 = [(0, 1), (1, 2), (2, 3), (3, 0)]
FIVE_NODE = [(0, 1), (0, 4), (1, 2), (1, 3), (2, 3), (3, 4)]
CYCLE6 = [(i, (i + 1) % 6) for i in range(6)]

# name: (n, edges, max cut)
GRAPHS = {
    "single edge": (2, [(0, 1)], 1),
    "K4": (4, K4, 4),
    "cycle4": (4, CYCLE4, 4),
    "5-node": (5, FIVE_NODE, 5),
    "cycle6": (6, CYCLE6, 6),
}

RESULT_KEYS = {"cut", "z", "evals", "time"}


def random_graph(n: int, seed: int) -> list:
    """Each possible edge is present with probability 1/2 (at least one edge)."""
    rng = np.random.default_rng(seed)
    edges = [(i, j) for i in range(n) for j in range(i + 1, n) if rng.random() < 0.5]
    return edges or [(0, 1)]


# Random graphs from 3 to 10 nodes, 4 of each size
RANDOM_GRAPHS = [(n, random_graph(n, 100 * n + s)) for n in range(3, 11) for s in range(4)]


def run_all(n: int, edges: list, costs: np.ndarray, seed: int = 0) -> dict:
    """Every classical method on one graph, called the way the API calls them."""
    return {
        "brute_force": classical.brute_force(n, costs),
        "greedy": classical.greedy(n, edges, costs, seed),
        "local_search": classical.local_search(n, costs, 5, seed),
        "random_sampling": classical.random_sampling(n, costs, 100, seed),
        "goemans_williamson": classical.goemans_williamson(n, edges, costs, seed),
    }


# ── Every method returns a real, valid cut ───────────────────────────────────

@pytest.mark.parametrize("graph", GRAPHS)
def test_every_method_returns_the_same_keys(graph):
    n, edges, _ = GRAPHS[graph]
    for method, result in run_all(n, edges, compute_costs(n, edges)).items():
        assert set(result) == RESULT_KEYS, method


@pytest.mark.parametrize("n, edges", RANDOM_GRAPHS)
def test_reported_cut_matches_the_returned_bitstring(n, edges):
    costs = compute_costs(n, edges)
    for method, result in run_all(n, edges, costs).items():
        assert 0 <= result["z"] < 2 ** n, method
        assert result["cut"] == costs[result["z"]], method


@pytest.mark.parametrize("n, edges", RANDOM_GRAPHS)
def test_no_method_beats_the_max_cut(n, edges):
    costs = compute_costs(n, edges)
    for method, result in run_all(n, edges, costs).items():
        assert result["cut"] <= costs.max(), method


# ── Brute force is exact ─────────────────────────────────────────────────────

@pytest.mark.parametrize("graph", GRAPHS)
def test_brute_force_finds_the_known_max_cut(graph):
    n, edges, max_cut = GRAPHS[graph]
    result = classical.brute_force(n, compute_costs(n, edges))
    assert result["cut"] == max_cut
    assert result["evals"] == 2 ** n


# ── Every method solves the small test graphs ────────────────────────────────

@pytest.mark.parametrize("graph", GRAPHS)
def test_every_method_solves_the_small_test_graphs(graph):
    n, edges, max_cut = GRAPHS[graph]
    for method, result in run_all(n, edges, compute_costs(n, edges)).items():
        assert result["cut"] == max_cut, method


# ── Quality guarantees ───────────────────────────────────────────────────────

@pytest.mark.parametrize("n, edges", RANDOM_GRAPHS)
def test_goemans_williamson_reaches_0_878_of_the_max_cut(n, edges):
    # 0.878 is the Goemans-Williamson approximation guarantee
    costs = compute_costs(n, edges)
    result = classical.goemans_williamson(n, edges, costs, seed=0)
    assert result["cut"] >= 0.878 * costs.max()


@pytest.mark.parametrize("n, edges", RANDOM_GRAPHS)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_greedy_and_local_search_cut_at_least_half_the_edges(n, edges, seed):
    # Both place every node on the side that cuts at least half its edges
    costs = compute_costs(n, edges)
    assert classical.greedy(n, edges, costs, seed)["cut"] >= len(edges) / 2
    assert classical.local_search(n, costs, 1, seed)["cut"] >= len(edges) / 2


@pytest.mark.parametrize("n, edges", RANDOM_GRAPHS[::4])
def test_local_search_ends_where_no_single_flip_helps(n, edges):
    costs = compute_costs(n, edges)
    z = classical.local_search(n, costs, 5, seed=0)["z"]
    assert all(costs[z ^ (1 << i)] <= costs[z] for i in range(n))


# ── Counts and reproducibility ───────────────────────────────────────────────

def test_random_sampling_counts_one_evaluation_per_shot():
    costs = compute_costs(5, FIVE_NODE)
    assert classical.random_sampling(5, costs, shots=37, seed=0)["evals"] == 37


def test_more_restarts_never_make_local_search_worse():
    n, edges = 10, random_graph(10, 7)
    costs = compute_costs(n, edges)
    one = classical.local_search(n, costs, restarts=1, seed=3)["cut"]
    many = classical.local_search(n, costs, restarts=10, seed=3)["cut"]
    assert many >= one


def test_same_seed_gives_the_same_result():
    n, edges = 10, random_graph(10, 11)
    costs = compute_costs(n, edges)
    first, second = run_all(n, edges, costs, seed=5), run_all(n, edges, costs, seed=5)
    for method in first:
        assert first[method]["cut"] == second[method]["cut"], method
        assert first[method]["z"] == second[method]["z"], method
