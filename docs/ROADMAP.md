# Project Roadmap

Satellite task-scheduling solved with QAOA on IBM Quantum hardware,
benchmarked honestly against exact classical solvers.

Status markers: ✓ done · → in progress · ○ todo

---

## Stage 0 — Refresher (background, no code)  ✓

Quantum gates, Pauli operators, QUBO formulation, Qiskit primitives overview.

---

## Day 1, Stage 1 — Small Max-Cut, simulator  ✓

| Item | Description | Status |
|---|---|---|
| 1.1 | Merge `infrastructure-setup` → `main` | ✓ |
| 1.2 | Python deps (`requirements.txt`) + GitLab CI pipeline | ✓ |
| 1.3 | 4-node cycle graph + brute-force Max-Cut solver | ✓ |
| 1.4 | Cost Hamiltonian as SparsePauliOp; energies verified against all 16 bitstrings | ✓ |
| 1.5 | QAOA p=1 circuit (ParameterVector, CNOT–Rz–CNOT cost layer, Rx mixer) | ✓ |
| 1.6 | SciPy COBYLA optimisation on Aer statevector; top bitstring = optimal cut | ✓ |
| 1.7 | Full pytest suite + CI test stage | ✓ |

---

## Day 1–2, Stage 2 — Satellite QUBO, 12 qubits  ✓

| Item | Description | Status |
|---|---|---|
| 2.1 | Seeded instance: 3 satellites × 4 targets, rewards + visibility + conflicts | ✓ |
| 2.2 | QUBO matrix builder; min-energy bitstring verified feasible over all 4096 states | ✓ |
| 2.3 | Classical optimum: brute-force + OR-Tools CP-SAT agree (reward = 22 for seed=42) | ✓ |
| 2.4 | QUBO → Ising (SparsePauliOp); QAOA runner accepts pre-built Hamiltonian | ✓ |
| 2.5 | Tuning sweep p∈{1,2,3}, multi-start (25 starts/p), warm start, penalty sweep, random baseline; results to JSON | ✓ |
| 2.6 | Exact statevector P(feasible) / P(optimal) instead of shot counts; evaluate seeds {42, 0, 7, 99, 123}, report medians | ✓ |

**See `docs/DECISIONS.md` (2026-11-30 and 2026-12-01) for the Stage 2 measurement results and chosen path forward.**

---

## Day 2, Stage 3 — Hardware-sized instance, infrastructure, hardware run  ✓

| Item | Description | Status |
|---|---|---|
| 3.1 | Hardware-sized instance (1 satellite × 6 targets, time-window conflicts) + classical reference (DP, OR-Tools, brute force); linear-ramp QAOA tuning on exact probabilities; size sweep 6/8/10/12 qubits with one chart | ✓ |
| 3.2 | Dockerfile (Python + Qiskit + OR-Tools, deterministic build); pinned requirements, `.dockerignore`; 102 tests pass in the container | ✓ |
| 3.3 | Docker image build in CI (GitLab container registry); Docker-in-Docker, tests run inside the image before push, tagged `:<commit>` and `:latest` | ✓ |
| 3.4 | Kubernetes Job spec for the QAOA run; ran the 6-qubit tuning on minikube (13 min, same results as local up to rounding) | ✓ |
| 3.5 | IBM Quantum API key as a protected CI variable (after key rotation); `main` protected and made the default branch | ✓ |
| 3.6a | Noisy rehearsal: transpile (optimization_level=3) + fake IBM backend, p ∈ {1,2}, 4000 shots; choose p. FakeFez: P(opt) 6.9% / 7.5% vs 1.6% random → **p=2 on ibm_fez** | ✓ |
| 3.6b | **One** hardware run (6 qubits, chosen p, ~4000 shots); success = clearly above random (1/64), pre-registered. ibm_fez, p=2: P(opt) 3.75% [3.05, 4.60] → **passed** | ✓ |

**Changed 2026-12-01:** the old 3.1 (classical benchmark for 15–20 qubits) is
replaced by the size sweep in 3.1. The 12-qubit Stage 2 result stays the main
finding; the 6-qubit instance exists because it is small enough for hardware.

**Note:** The optional constraint-preserving mixer / feasible-state
initialisation experiment is **not** part of Stage 3. It is an add-on after
3.6 completes, only if time remains.

---

## Day 3 — Analysis and reporting  ✓

| Item | Description | Status |
|---|---|---|
| 4.1 | Fetch hardware results from IBM Quantum (`run_stage3_hardware.py --fetch`) | ✓ |
| 4.2 | Compare to classical optimum, simulator, and random baseline (DECISIONS.md, 2026-12-14) | ✓ |
| 5.1 | Comparison plots (simulator vs hardware vs random vs classical): `docs/figures/stage3_comparison.png` | ✓ |
| 5.2 | Honest README summary: state what QAOA achieved and what it did not | ✓ |

**Project complete 2026-12-14.** Optional follow-ups (constraint-preserving mixer, CVaR
objective, error mitigation) were not done; each would be a new, separately registered
experiment.
