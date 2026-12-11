# Backend 1 demo: talking points

About **3 minutes**: 3 slides and one short live step. The full write-up, with the details behind every
number, is in [REPORT_BACKEND1.md](REPORT_BACKEND1.md).

## Before the demo

- Open `notebooks/benchmarks.ipynb` in VS Code, already run, scrolled to the top.
- Open a terminal in the repo with the venv active (`.venv\Scripts\activate`).
- Have the four charts in `notebooks/figures/` ready as slide images.

---

## Slide 1: One circuit, three quantum simulators (about 1 min)

**On screen:** the speed chart (`simulator_speed.png`).

**Say:**
- "My part is the quantum algorithm: QAOA, which looks for the best way to cut a graph in two."
- "The circuit has two kinds of layers: a cost layer that rewards cutting edges, and a mixer layer that
  explores. Angles γ and β set each layer, and a classical optimizer tunes them."
- "We run the same circuit on two real quantum-simulator libraries, **Qiskit Aer** and **PennyLane**, plus our
  own NumPy version as a reference."
- "All three give the same probabilities, to ten decimal places, on every graph we tried."
- "NumPy is fastest because it skips building a general circuit. The libraries matter because the same
  code could later run on real quantum hardware. Even so, a full 8-node solve takes under half a second on
  any of them."

**Live (15 s):** run `python -m pytest -q` in the terminal: "121 tests, all passing in about 10 seconds;
they check the three simulators against each other."

---

## Slide 2: Depth helps, until noise arrives (about 1 min)

**On screen:** `ratio_vs_depth.png`, then `noise_vs_depth.png`.

**Say:**
- "With no noise, more layers means better cuts. At depth 2, K4 and the 4-cycle always land on their
  best cut. The 5-node graph is harder: it climbs from 82% at depth 1 to 96.5% at depth 3."
- "Real quantum computers are noisy, so we simulate that too: every gate has a small chance of scrambling
  the qubits."
- (point at the crossing lines) "Here is the surprise. More layers means more gates, and more gates means more
  noise. At 5% gate noise depth 2 already beats depth 3, and at 15% the simplest circuit, depth 1, wins."
- "So on real hardware, the best depth depends on how noisy the machine is."

---

## Slide 3: Error mitigation wins most of it back (about 1 min)

**On screen:** the mitigation table (copy it from section 7.4 of the report, or show the notebook output).

**Say:**
- "We can't remove noise, but we can correct for it afterwards. We use two methods."
- "**Readout fix:** we know how often a qubit is misread, so we undo that mathematically."
- "**Zero-noise extrapolation:** we run the circuit at 1, 3 and 5 times the noise, draw a curve through the
  results, and read off what zero noise would give."
- "Alone they recover a third and a half of the loss. Together they recover **89%** on average. At depth 1
  we land almost exactly on the noise-free answer."
- "Both are built into the solver, and the web app's API lets you switch them on."
  (Check before the demo that the real `/api/solve` noise path, Backend 2 task B2.8, is merged. If not,
  say "will let you" instead.)

---

## Likely questions

**Is this a real quantum computer?**
No, these are simulators on a normal computer. Qiskit Aer and PennyLane are the same tools used to prepare
circuits for real hardware, and our noise model copies the main errors real devices make.

**Why only small graphs?**
Simulating n qubits takes 2ⁿ numbers, or 4ⁿ with noise. That is why the noisy simulation stops at 8 nodes.
This is a limit of simulation, not of QAOA.

**Does QAOA beat classical algorithms?**
Not at this size: a normal computer can check every cut of a 12-node graph instantly. The point is to show how
the quantum method works and how noise and mitigation affect it, at sizes we can verify exactly.

**How do you know the results are right?**
Three independent simulators agree to 10 decimal places, small graphs are checked against the exact best cut,
and 121 automated tests check the code.

**Why is Richardson extrapolation the default?**
It recovered the most here (89%, against 61% linear and 65% exponential). The catch: on real hardware with a
limited number of measurements it amplifies random error, so the other fits can be safer there.
