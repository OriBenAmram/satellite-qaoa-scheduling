# Architecture and Experiment Decisions

## 2026-11-30 — Stage 2 results and chosen path

### What we got

The full pipeline works end to end: seeded instance → QUBO matrix → Ising
Hamiltonian (SparsePauliOp) → QAOA on the Qiskit Aer statevector simulator →
results saved to JSON. CI is green. Classical solver (OR-Tools CP-SAT) finds
the optimum (reward = 22) instantly.

### Numbers  (seed=42 instance, 12 qubits, 4096 shots each)

| Method | P(feasible) | P(opt) | Best reward | Top bitstring feasible? |
|---|---|---|---|---|
| Random uniform (seed=0) | 0.15% | 0.02% | 22 | no |
| Random uniform (seed=1) | 0.15% | 0.00% | 16 | no |
| Random uniform (seed=2) | 0.17% | 0.02% | 22 | no |
| QAOA p=1 (best of 4 starts) | 0.20% | 0.00% | 16 | no |
| QAOA p=2 (best of 4 starts) | 0.46% | 0.42% | 22 | no |
| QAOA p=3 (best of 4 starts) | 0.05% | 0.02% | 22 | no |
| Classical (OR-Tools) | 100% | 100% | 22 | yes |

The seed=42 instance has only ~6–7 feasible bitstrings out of 4096 (the
visibility constraints reduce the theoretical 24 valid permutations).

P(feasible) for the random baseline is ~0.15–0.17%.  For p=2 with the
best starting point, P(feasible)=0.46% and P(opt)=0.42% — roughly 3× and
~20× above random, respectively.  For p=1 and p=3 the improvement is not
consistent.  The top-measured bitstring was infeasible in every QAOA run.

### Interpretation

The signal is weak and fragile.  The improvement at p=2 is real on this one
run with one specific starting point, but it disappears with other starting
points and other p values.  **We do not claim QAOA "solved" the problem.**

The result is nonetheless useful: it shows the pipeline works, the QUBO
encodes the constraints correctly, and there is *some* sensitivity of the
quantum state to the feasibility landscape that random sampling lacks.

### Why we keep and report it

The goal of the project is an honest, well-measured benchmark (QAOA vs
random vs classical), not a QAOA win.  Reporting the full distribution of
outcomes across starting points, rather than cherry-picking the best seed,
is part of that commitment.

### Chosen path

a. Merge `stage-2` → `main`.  
b. Strengthen the measurement: multi-start (25 starts per p), warm start
   for p=3 from optimal p=2 parameters, penalty sweep, random baseline —
   all in one reproducible script.  Report median, mean and max across
   starts, not just the best run.  
c. Continue with the roadmap (Stage 3: larger instance, Docker, CI, IBM
   Quantum hardware run).  
d. Constraint-preserving mixer / feasible-state initialisation is an
   optional experiment after Stage 3 completes, **not** a prerequisite.

### Rejected for now

- Increasing p before fixing the multi-start statistics: doing so would
  just cherry-pick a luckier starting point and misrepresent the typical
  performance.  
- Switching to an easier instance: the seed=42 instance is what it is;
  we report it honestly.
