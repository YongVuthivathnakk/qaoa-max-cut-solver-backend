# API contract

How the frontend and backend talk. The source of truth is the Pydantic models in `models/request.py` and
`models/response.py`; [`openapi.json`](openapi.json) is generated from them. **Never hand-write API types:
generate them from `openapi.json`.**

> **Status: live.** All three endpoints run the real solvers (QAOA on Qiskit Aer, PennyLane or NumPy; the
> noisy density-matrix simulation with error mitigation; the classical baselines). The shapes are the same as
> in the sample-data version, so types generated earlier still work.

### How long a request takes

| Request | Typical time |
|---|---|
| `/api/solve` without noise, depth 1 | under 1 s (up to a few seconds at 12 nodes or depth 3) |
| `/api/solve` with noise, up to 6 nodes, depth 1 | a few seconds |
| `/api/solve` with noise, 7–8 nodes or depth ≥ 2 | tens of seconds; 8 nodes at depth ≥ 2 usually hits the time limit (504) |
| `/api/noise-sweep` | about one noisy solve per sweep value |

Show a loading state while waiting, and don't let the frontend's fetch give up before the server's 60 s limit.

## Base URL

| Where | URL |
|---|---|
| Local | `http://localhost:8000` (frontend reads it from `NEXT_PUBLIC_API_URL`) |
| Interactive docs | `http://localhost:8000/docs` |

## Endpoints

| Method | Path | Request | Response |
|---|---|---|---|
| GET | `/api/health` | none | `{"status": "ok"}` |
| POST | `/api/solve` | `SolveRequest` | `SolveResponse` |
| POST | `/api/noise-sweep` | `NoiseSweepRequest` | `SweepResponse` |

## Conventions

- **Nodes** are numbered `0 … n-1`. An **edge** is a pair of node numbers, e.g. `[0, 1]`.
- **Bitstrings** have one character per node, **node 0 on the right**: for 4 nodes, `"0001"` puts node 0 on
  side 1 and the rest on side 0. Every bitstring key and value in a response uses this order.
- **Angles**: `params.gamma` and `params.beta` each have `p` values.
- **Ratios** are `cut / max_cut`, between 0 and 1.
- Fields that don't apply are **left out** of `/api/solve` responses (e.g. no `qaoa.noise` when noise is off,
  no `counts` unless the simulator is `qiskit_aer`). Treat them as optional.

## `POST /api/solve`

### Request (`SolveRequest`)

| Field | Type | Default | Allowed |
|---|---|---|---|
| `nodes` | int[] | required | 2–12 nodes, exactly `0 … n-1` |
| `edges` | [int, int][] | required | at least 1; no self-loops, no duplicates, only existing nodes |
| `p` | int | 1 | 1–3 (circuit depth) |
| `restarts` | int | 10 | 1–20 (1–10 when noise is on) |
| `seed` | int | 42 | 0 – 4 294 967 295 |
| `algorithms` | string[] | `["qaoa", "brute_force", "greedy", "local_search"]` | also `random_sampling`, `goemans_williamson` |
| `backend` | string | `"qiskit_aer"` | `"qiskit_aer"`, `"pennylane"`, `"numpy"` (which simulator runs QAOA) |
| `shots` | int | 1024 | 100–100 000 (used by `qiskit_aer`) |
| `noise` | NoiseConfig \| null | null | needs ≤ 8 nodes |
| `mitigation` | MitigationConfig \| null | null | needs `noise` |
| `objective` | ObjectiveConfig \| null | null | |

**NoiseConfig:** `p1` (0–0.05, 1-qubit gate noise), `p2` (0–0.2, 2-qubit gate noise), `readout` (0–0.5,
symmetric misread chance), optional `r01` / `r10` (override `readout` per direction), optional `shots`,
`train_on` (`"noisy"` \| `"ideal"`), `shot_noise_in_optimizer` (bool).

**MitigationConfig:** `readout` (bool), `zne` (bool), `zne_factors` (distinct odd numbers 1–9, default
`[1, 3, 5]`), `zne_method` (`"linear"` \| `"richardson"` \| `"exponential"`, default `"richardson"`).

**ObjectiveConfig:** `type` (`"mean"` \| `"cvar"`), `alpha` (0–1].

Example:

```json
{
  "nodes": [0, 1, 2, 3],
  "edges": [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]],
  "p": 1,
  "backend": "pennylane",
  "algorithms": ["qaoa", "goemans_williamson"]
}
```

### Response (`SolveResponse`)

```text
graph       { nodes, edges, max_cut }
qaoa        null when "qaoa" isn't in algorithms, otherwise:
  expected_cut, approximation_ratio, optimal_bitstrings[], probabilities{bitstring: prob},
  params{gamma[], beta[]}, p, evaluations, time_seconds
  backend                         "qiskit_aer" | "pennylane"   (left out for numpy)
  shots, counts{bitstring: n}, circuit_qasm                    (qiskit_aer only)
  noise                                                        (only when noise is on)
    model, random_guess_ratio, gate_counts{h, rx, rzz, cnot_equivalent},
    ideal / noisy: { expected_cut, approximation_ratio, p_optimal, probabilities, most_frequent_bitstring,
                     best_of_shots? }
    mitigated[]:   { name: "readout" | "zne" | "readout+zne", expected_cut, approximation_ratio,
                     p_optimal?, probabilities, zne?{factors, values, method, fit} }
    cvar?          { alpha, value }
classical   { <algorithm>: { cut, bitstring, ratio, evaluations, time_seconds } }
```

## `POST /api/noise-sweep`

### Request (`NoiseSweepRequest`)

`nodes`, `edges` (as above, but **≤ 6 nodes**), `noise` (required), `mitigation`, `objective`,
`restarts` (1–5, default 3), `seed`, and `sweep`:

| `sweep.kind` | `sweep.values` (1–8 of them) | Meaning |
|---|---|---|
| `"p"` | each 1, 2 or 3 | circuit depth on the x-axis |
| `"p2"` | each 0–0.2 | 2-qubit noise strength on the x-axis |

### Response (`SweepResponse`)

```text
random_guess_ratio
points[]   { x, ideal, noisy, readout?, zne?, readout_zne? }   sorted by x; values are ratios
```

## Errors

| Status | When | Body |
|---|---|---|
| 422 | The request breaks a rule above | `{"detail": [{ "loc": [...], "msg": "...", ... }]}`; `msg` is readable, show it to the user |
| 503 | The server is busy with other solves (2 at a time by default) | `{"detail": "..."}`; retry after the number of seconds in the `Retry-After` header |
| 504 | The solve went over the time limit (60 s by default) | `{"detail": "..."}`; the message suggests fewer restarts, a lower `p` or a smaller graph, so show it to the user |

## Generating the frontend types

From the frontend repo, with the backend repo next to it:

```bash
npx openapi-typescript ../qaoa-max-cut-solver-backend/docs/openapi.json -o lib/openapi.d.ts
```

Or, with the backend running: `npx openapi-typescript http://localhost:8000/openapi.json -o lib/openapi.d.ts`.

## Changing the contract

1. Change `models/` (and `main.py` if an endpoint changes).
2. Run `python scripts/export_openapi.py` to regenerate `docs/openapi.json`; `tests/test_contract.py` fails until you do.
3. Update this file.
4. Backend 2 and Frontend 1 review the change together; Frontend 1 regenerates the types.
