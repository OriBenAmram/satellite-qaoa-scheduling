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

---

## 2026-12-01 — Exact probabilities across five instances (roadmap 2.6)

### Why we changed the measurement

The full 2.5 run (25 COBYLA starts per p, 4096 shots, 2h49m) gave medians at
or below random:

| Method (seed=42) | P(feas) median | P(feas) max | P(opt) median | P(opt) max |
|---|---|---|---|---|
| Random uniform (avg of 3) | 0.154% | — | 0.016% | — |
| QAOA p=1 | 0.073% | 1.245% | 0.000% | 0.366% |
| QAOA p=2 | 0.122% | 3.589% | 0.000% | 0.806% |
| QAOA p=3 | 0.195% | 7.764% | 0.024% | 0.391% |

With 6 feasible states out of 4096, each run saw only 3–8 feasible shots, so
these numbers are shot noise. "Max of 25" is selection-biased. And one
instance says nothing general.

**Decision:** stop estimating from shots. After COBYLA converges, take the
final statevector and sum |amplitude|² over the feasible / optimal basis
states exactly (`exact_probabilities` in `src/optimize.py`). Evaluate five
instance seeds and report medians across them. No further penalty or
warm-start tuning.

**Start selection:** for each (seed, p) we report the start with the
lowest ⟨H⟩, which is the start one would pick in practice without knowing
the answer, plus the median over starts. We no longer report the max.

### Numbers  (`run_stage2_exact.py`, seeds 42/0/7/99/123, 5 starts per p, 19 min)

Classical reference: brute force and OR-Tools agree on every instance
(optima 22, 20, 23, 28, 26). Each instance has exactly one optimal state and
2–14 feasible states out of 4096.

Median across the five instances ("×rand" = ratio to uniform random,
computed per instance, then the median taken):

| Method | P(feas) | ×rand | P(opt) | ×rand |
|---|---|---|---|---|
| Random uniform (exact) | 0.146% | 1.00 | 0.024% | 1.00 |
| QAOA p=1, lowest ⟨H⟩ | 0.424% | 1.65 | 0.017% | 0.71 |
| QAOA p=2, lowest ⟨H⟩ | 0.382% | 2.42 | 0.043% | 1.78 |
| QAOA p=3, lowest ⟨H⟩ | 0.371% | 2.17 | 0.053% | 2.19 |
| QAOA p=3, median of starts | 0.348% | 2.21 | 0.025% | 1.04 |
| OR-Tools | 100% | — | 100% | — |

Per-instance P(opt) ratios range from 0.02× (seed 42, p=1) to 35× (seed 0,
p=2). The best single value is P(opt) = 0.86% (seed 0, p=2).

### Interpretation

1. **QAOA is at most a little better than random on these instances.**
   The median gain is about 2×, but the spread between instances is huge
   and five instances with five starts each are not enough to call it
   significant.
2. **It is nowhere near classical.** Even the best case needs about 116
   shots on average to see the optimum once. OR-Tools solves it exactly in
   milliseconds.
3. **The optimizer, not the depth, is the bottleneck.** A p=3 circuit can
   represent every p=2 state, so its best ⟨H⟩ should be at least as low.
   Yet for 4 of 5 seeds the best p=3 ⟨H⟩ is higher. COBYLA from 5 random
   starts gets stuck in local minima. Most final ⟨H⟩ values are positive:
   the penalty terms still dominate the energy.
4. **Lower ⟨H⟩ does not reliably mean higher P(opt).** Example: seed 42,
   p=2, ⟨H⟩ = −11.2 but P(opt) = 0.008%. Minimizing ⟨H⟩ is a weak proxy
   for finding the optimum when penalties dominate.

### Chosen path

a. Stage 2 is closed. The conclusion from 2.5 stands, now on clean data.  
b. Continue with Stage 3 (infrastructure, then one hardware run). The
   hardware run measures how noise changes the distribution relative to
   the exact simulator; it is not expected to beat random by more.  
c. Optional, only if time remains after 3.6: one CVaR-objective experiment,
   which targets point 4 directly by optimizing the best tail of the
   distribution instead of the mean.

### Rejected for now

- More starts or larger p to chase a better number: point 3 shows more
  depth does not help without a better optimizer, and more starts would
  only add another selection effect.
- Reporting only the best instance (seed 0 or 99): we report the median
  across all five.
