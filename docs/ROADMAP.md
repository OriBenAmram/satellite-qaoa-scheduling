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

## Day 1–2, Stage 2 — Satellite QUBO, 12 qubits  →

| Item | Description | Status |
|---|---|---|
| 2.1 | Seeded instance: 3 satellites × 4 targets, rewards + visibility + conflicts | ✓ |
| 2.2 | QUBO matrix builder; min-energy bitstring verified feasible over all 4096 states | ✓ |
| 2.3 | Classical optimum: brute-force + OR-Tools CP-SAT agree (reward = 22 for seed=42) | ✓ |
| 2.4 | QUBO → Ising (SparsePauliOp); QAOA runner accepts pre-built Hamiltonian | ✓ |
| 2.5 | Tuning sweep p∈{1,2,3}, multi-start (25 starts/p), warm start, penalty sweep, random baseline; results to JSON | ✓ |
| 2.6 | Exact statevector P(feasible) / P(optimal) instead of shot counts; evaluate seeds {42, 0, 7, 99, 123}, report medians | → |

**See `docs/DECISIONS.md` (2026-11-30) for the Stage 2 measurement results and chosen path forward.**

---

## Day 2, Stage 3 — Scale-up and hardware run  ○

| Item | Description | Status |
|---|---|---|
| 3.1 | Classical benchmark for 15–20 qubit instance (OR-Tools + brute force where feasible) | ○ |
| 3.2 | Dockerfile (Python + Qiskit + OR-Tools, deterministic build) | ○ |
| 3.3 | Docker image build in CI (GitLab container registry) | ○ |
| 3.4 | Kubernetes Job spec for the QAOA run | ○ |
| 3.5 | IBM Quantum API key as a protected CI variable (after key rotation) | ○ |
| 3.6 | Transpile circuit + **one** hardware run at end of day | ○ |

**Note:** The optional constraint-preserving mixer / feasible-state
initialisation experiment is **not** part of Stage 3. It is an add-on after
3.6 completes, only if time remains.

---

## Day 3 — Analysis and reporting  ○

| Item | Description | Status |
|---|---|---|
| 4.1 | Fetch hardware results from IBM Quantum | ○ |
| 4.2 | Compare to classical optimum, simulator, and random baseline | ○ |
| 5.1 | Comparison plots (simulator vs hardware vs random vs classical) | ○ |
| 5.2 | Honest README summary: state what QAOA achieved and what it did not | ○ |
