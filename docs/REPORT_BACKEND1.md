# Backend 1: quantum algorithms

**Status:** draft for the team report. All numbers come from
[`notebooks/benchmarks.ipynb`](../notebooks/benchmarks.ipynb) (seed 0) and can be reproduced with the steps at
the end.

## 1. Summary

Backend 1 is the quantum part of the Max-Cut solver. It takes a graph and finds a good cut with QAOA (the
Quantum Approximate Optimization Algorithm). The same circuit runs on three simulators:

- a **NumPy** statevector, the reference implementation
- **Qiskit Aer**
- **PennyLane**

On top of this sit a **noise model** that behaves like real hardware, and two **error-mitigation** methods.

Main results:

- All three simulators give the same probabilities, to 1e-10, on every test graph from 4 to 12 nodes.
- With no noise, depth p = 2 finds the exact max cut of K4 and the 4-cycle. On a 5-node graph, p = 3 reaches
  96.5% of the max cut.
- Under realistic gate noise a shallow circuit is often better. From p2 = 0.05, depth 2 beats depth 3; from
  p2 = 0.15, depth 1 is best.
- Readout fix plus zero-noise extrapolation wins back **89%** of the result lost to noise on average, and
  96–98% at depth 1.
- 121 automated tests check all of this.

## 2. What was built

| Module | What it does |
|---|---|
| `solvers/graph_utils.py` | Cut value of every one of the 2ⁿ bitstrings (the cost table) |
| `solvers/qaoa_solver.py` | NumPy statevector QAOA and the optimizer loop (`run_qaoa`) |
| `solvers/qaoa_qiskit.py` | The same circuit in Qiskit, run on Qiskit Aer; final answer sampled with shots (`run_qaoa_qiskit`) |
| `solvers/qaoa_pennylane.py` | The same circuit in PennyLane: `default.qubit` without noise, `default.mixed` with noise (`run_qaoa_pennylane`) |
| `solvers/noise_model.py` | Density-matrix gates, depolarizing noise, readout error |
| `solvers/qaoa_density.py` | Noisy QAOA on a density matrix (`measured_probs`, `run_qaoa_noisy`, CVaR objective) |
| `solvers/mitigation.py` | Readout correction (`readout_mitigate`) and zero-noise extrapolation (`run_zne`) |

## 3. How the circuit is built

All three simulators build exactly the same circuit:

1. A Hadamard gate on every qubit, giving an equal mix of all cuts.
2. For each layer k = 1 … p:
   - **cost layer:** a ZZ rotation by γₖ on every edge (`RZZ(-γ)` in Qiskit, `IsingZZ(-γ)` in PennyLane)
   - **mixer layer:** `RX(2βₖ)` on every qubit
3. Measure all qubits.

The parameters are stored as `[γ₁ … γₚ, β₁ … βₚ]`. Bit order is little-endian: node 0 is the rightmost bit.
This is Qiskit's order, and PennyLane is made to match by measuring the wires in reverse.

**Optimizer.** COBYLA (up to 500 steps) with random restarts. Each restart begins from γ in [0, π] and β in
[0, π/2], and the best restart wins. A fixed seed makes every run reproducible. Each solver accepts a deadline
and checks it on every evaluation, so the API can stop a long solve.

## 4. Three simulators, one answer

The project uses real quantum-simulator libraries, with NumPy kept as the reference. Cross-check tests run the
same angles through each simulator and compare the 2ⁿ probabilities:

| Check | Graphs | Result |
|---|---|---|
| Qiskit Aer vs NumPy | K4, 4-cycle | equal |
| PennyLane vs NumPy, and vs Qiskit Aer | K4, 4-cycle, 5-node | equal |
| Noisy PennyLane (`default.mixed`) vs our density-matrix model | K4, 4-cycle, 5-node | equal, with gate noise, readout error and folding |
| All three, in the speed benchmark | random graphs, 4–12 nodes | equal at every size |

On a full solve of an 8-node graph (20 edges, max cut 14), all three reach the same result: expected cut 11.7356
(83.8% of the max cut).

## 5. Noise model

Real quantum computers make errors. The noise model adds three kinds of error, using Qiskit's conventions:

- **1-qubit gate noise `p1`:** after every H and RX gate, the qubit is replaced by a random state with
  probability `p1` (depolarizing).
- **2-qubit gate noise `p2`:** after every edge's ZZ gate, the pair of qubits is depolarized with probability
  `p2`. In PennyLane this is written as a 16-term Kraus channel.
- **Readout error:** a 0 is read as 1 with probability `r01`, and a 1 as 0 with probability `r10`. The two can
  differ, as they do on real devices.

The noisy circuit is simulated as a density matrix (2ⁿ × 2ⁿ), so it is limited to 8 nodes.

## 6. Error mitigation

- **Readout fix:** the readout error is known, so its effect on the probabilities can be undone by inverting
  the 2 × 2 confusion matrix on each qubit. Small negative values that this creates are clipped, and the result
  is renormalized.
- **Zero-noise extrapolation (ZNE):** the circuit is run at noise ×1, ×3 and ×5. The noise is scaled up by
  *gate folding*: each gate G is replaced by G G† G, which does the same thing but with three times the noise.
  A curve is fitted through the three results and read at noise ×0. Three fits are offered: linear,
  Richardson and exponential.
- **Both:** the readout fix is applied to every ZNE run before extrapolating.

## 7. Results

### 7.1 Deeper circuits, better cuts (no noise)

![Approximation ratio by depth](../notebooks/figures/ratio_vs_depth.png)

| Graph | p = 1 | p = 2 | p = 3 |
|---|---|---|---|
| K4 (max cut 4) | 92.4% | 100% | 100% |
| 4-cycle (max cut 4) | 75.0% | 100% | 100% |
| 5-node (max cut 5) | 82.2% | 92.5% | 96.5% |

*Approximation ratio = expected cut / max cut. NumPy simulator, 20 restarts.*

On the 5-node graph, the chance of measuring an optimal cut rises from 41.5% (p = 1) to 70.7% (p = 2) and
85.0% (p = 3). A deeper circuit costs more optimizer work: the 5-node graph needs about 770 evaluations at
p = 1 and 8,700 at p = 3.

### 7.2 Simulator speed

![Simulator speed](../notebooks/figures/simulator_speed.png)

| Nodes | NumPy | Qiskit Aer | PennyLane |
|---|---|---|---|
| 4 | 0.04 ms | 0.41 ms | 0.68 ms |
| 8 | 0.08 ms | 0.74 ms | 1.90 ms |
| 12 | 0.33 ms | 1.58 ms | 5.90 ms |

*Time for one circuit evaluation, median of 15 runs. Timings vary slightly from run to run.*

NumPy is fastest, about 5–12× faster than Qiskit Aer and 17–24× faster than PennyLane. It applies the cost
layer as a single multiply by a precomputed table, while the libraries build and run a general gate-by-gate
circuit. The libraries are slower here, but they are what would carry over to real quantum hardware. On a full
8-node solve, the difference is 0.12 s (NumPy), 0.36 s (Qiskit Aer) and 0.49 s (PennyLane): small enough for an
interactive web app.

### 7.3 Noise lowers the result

![Noise ladder](../notebooks/figures/noise_ladder.png)

The angles are optimized without noise, then run with growing gate noise (p1 = p2 / 10, no readout error).
Every graph loses 10–11 percentage points between no noise and p2 = 0.2, but stays above a random cut
(K4 75%, 4-cycle 50%, 5-node 60%).

![Noise vs depth](../notebooks/figures/noise_vs_depth.png)

| p2 | p = 1 | p = 2 | p = 3 |
|---|---|---|---|
| 0 | 82.2% | 92.5% | **96.5%** |
| 0.02 | 80.8% | 88.1% | **89.3%** |
| 0.05 | 78.7% | **82.5%** | 81.0% |
| 0.10 | **75.7%** | 75.5% | 71.9% |
| 0.20 | **70.8%** | 67.1% | 63.7% |

*5-node graph; the best depth at each noise level is in bold.*

A deeper circuit has more gates, and every gate adds noise. As noise grows, the best depth moves from 3 to 2 to
1. **On noisy hardware, the best depth depends on the noise level.**

### 7.4 Error mitigation wins most of it back

Noise setting: p1 = 0.005, p2 = 0.05, r01 = 0.02, r10 = 0.05. ZNE uses noise ×1, ×3, ×5 with a Richardson fit.

| Graph | p | No noise | Raw | Readout fix | ZNE | Both |
|---|---|---|---|---|---|---|
| K4 | 1 | 92.4% | 87.4% | 89.4% | 89.9% | 92.3% |
| K4 | 2 | 100.0% | 88.0% | 90.1% | 94.1% | 97.2% |
| 4-cycle | 1 | 75.0% | 68.7% | 71.7% | 71.5% | 74.9% |
| 4-cycle | 2 | 100.0% | 80.1% | 84.8% | 90.6% | 97.0% |
| 5-node | 1 | 82.2% | 76.2% | 78.7% | 79.0% | 82.0% |
| 5-node | 2 | 92.5% | 79.4% | 82.5% | 86.3% | 90.4% |

Average share of the noise loss won back:

| Method | Gap recovered |
|---|---|
| Readout fix | 33% |
| ZNE | 49% |
| **Both** | **89%** |

The two methods fix different errors (readout and gate noise), so they add up. Of the three ZNE fits,
Richardson recovers the most here (89%, against 61% for linear and 65% for exponential), which is why it is the
API's default.

## 8. Testing

121 automated tests (`pytest`) run in about 10 seconds:

| Test file | Tests | Covers |
|---|---|---|
| `test_qaoa_numpy.py` | 13 | cut values, bit order, normalization, known results (4-cycle p = 1 reaches 3.0), reproducibility, deadline |
| `test_noise_model.py` | 20 | density-matrix gates, depolarizing at p = 0 and p = 1, trace stays 1, readout error |
| `test_qaoa_density.py` | 22 | zero noise equals NumPy; noise lowers the cut; folding; CVaR; noisy optimizer |
| `test_mitigation.py` | 15 | readout correction undoes readout error; ZNE is exact on straight-line data and closer to noiseless than raw |
| `test_qaoa_qiskit.py` | 9 | Qiskit Aer vs NumPy, shots and counts |
| `test_qaoa_pennylane.py` | 42 | PennyLane vs NumPy and Qiskit Aer, solver results, noisy PennyLane vs the density-matrix model |

## 9. Limitations

- **Small graphs only.** Simulating n qubits takes 2ⁿ numbers, or 4ⁿ with noise, so the noisy path stops at 8
  nodes. This is the limit of simulation, not of QAOA.
- **Simulated noise.** The noise model is a standard simplification (depolarizing plus readout error). Real
  devices also have, for example, crosstalk and limited qubit connectivity.
- **Exact probabilities in the benchmarks.** Real hardware estimates each result from a finite number of shots.
  Richardson extrapolation amplifies that shot noise most, so on hardware a linear or exponential fit may be the
  safer choice.
- **Fixed angles in the noise study.** Sections 7.3 and 7.4 reuse angles optimized without noise. Optimizing
  directly under noise (`run_qaoa_noisy`) can do slightly better.

## 10. How to reproduce

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r notebooks/requirements.txt
python -m pytest                      # 121 passed
$env:PYTHONUTF8 = "1"                 # Windows only: read the notebook as UTF-8
jupyter execute notebooks/benchmarks.ipynb --inplace
```

The full notebook takes about a minute. The figures are written to `notebooks/figures/`. You can also open
the notebook in VS Code and choose **Run All**.
