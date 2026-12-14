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

---

## 2026-12-01 — Stage 3 change of direction: a 6-qubit instance for hardware

### Why a smaller instance for the hardware run

The 12-qubit satellite QUBO has 43 Pauli terms, many of them ZZ couplings
between qubits that are not neighbours on an IBM chip. After transpiling
(rewriting the circuit for the chip's native gates and connectivity), each
non-neighbour coupling needs extra SWAP gates, and every gate adds noise. At
that depth, today's hardware is expected to output close to uniform random
bitstrings. A run like that would tell us nothing about QAOA, only that the
noise won.

So the one hardware run uses a new, smaller problem that still has real
constraints:

- **1 satellite, 6 targets, 6 qubits.** Target j can only be imaged in a time
  window and gives reward r_j. Two targets conflict if their windows overlap
  or are closer than the satellite's slew (turning) time. x_j = 1 means
  "image target j".
- QUBO: minimize −Σ r_j x_j + D·Σ_{conflicts} x_j x_k with D = 20 (greater
  than the max reward of 10).
- This is weighted interval scheduling, which is solvable exactly by
  dynamic programming in polynomial time. **It is classically easy.** The
  hardware run is a demonstration of the full pipeline on a real device, not
  a test of quantum advantage.

**The 12-qubit Stage 2 result remains the main finding of the project.**

### Why the old 3.1 is dropped

The old 3.1 was a classical benchmark at 15–20 qubits. It is replaced by a
size sweep at 6/8/10/12 qubits on the time-window problem, with exact
probabilities for QAOA, random and the classical optimum, shown in one chart.
That sweep answers the question we actually care about (how QAOA's
advantage over random changes with size) at sizes where exact simulation is
fast.

### Tuning method

- Exact statevector probabilities only, with no shots (as in 2.6).
- **Linear-ramp initialization** instead of random starts:
  γ_k = Δ·(k−½)/p and β_k = **−**Δ·(1−(k−½)/p) for layers k = 1..p
  (sign corrected 2026-12-01, see the entry below). This imitates
  an adiabatic schedule, where the cost term grows while the mixer shrinks.
  COBYLA then refines from that start. H is rescaled by its largest
  |coefficient|, so one Δ grid fits every instance.
- Δ (and the optimized angles) are chosen by **lowest ⟨H⟩**, never by
  P(opt), so the tuning never looks at the answer.

### Success criterion for the hardware run (fixed before any run)

- **Instance:** the time-window instance with 6 targets and seed = 42, fixed
  now, before we have looked at it, so we cannot choose a convenient
  instance afterwards.
- **Choice of p:** run p = 1 and p = 2 on a noisy fake IBM backend (a
  simulation using a real chip's error rates) with optimization_level=3 and
  4000 shots. Hardware uses the p whose noisy P(opt) has the higher lower
  99% Wilson bound. That choice is recorded here before submitting.
- **Hardware run:** exactly one job, about 4000 shots, optimization_level=3.
- **Success:** the lower bound of the 99% Wilson confidence interval for
  hardware P(opt) is above the random baseline n_opt / 64 (that is 1/64 ≈ 1.56%
  if the optimum is unique). P(feas) is reported against
  n_feasible / 64 in the same way, as a secondary result.
- **No target numbers are promised.** If the result is not clearly above
  random, that is the result, and we report it with the noisy-simulator and
  exact-simulator values next to it.

---

## 2026-12-01 — Correction: the mixer angle β must be negative

The Stage 3 entry above first wrote the linear ramp with β_k > 0. That is
wrong for our circuit.

**Why:** the circuit starts in |+…+⟩, which is the lowest-energy state of
−Σ X_i. An annealing schedule must therefore evolve under −Σ X. Our mixer
gate is Rx(2β) = exp(−iβX), which is evolution under −X only when β < 0.
With β > 0 the "anneal" runs towards the **highest**-energy state.

**Measured** (6 qubits, seed 42, plain ramp without the optimizer, Δ = 1):

| p | P(opt), β > 0 | P(opt), β < 0 |
|---|---|---|
| 2 | 0.1% | 7.7% |
| 10 | 0.0% | 17.0% |
| 20 | 0.0% | 24.7% |

(random guessing: 1/64 ≈ 1.6%)

**Decision:** `linear_ramp_x0` uses β_k = −Δ·(1−s_k). A regression test
(`test_linear_ramp_anneals_towards_optimum`) fails if the sign is flipped.

**Stage 2 is not affected:** its random starts were drawn from [0, 2π], which
already covers both signs.

This is the same family of mistake as the Stage 2 cost-sign bug (negating
the cost function, which made QAOA seek the worst state). Lesson recorded:
check every sign against a case where the right answer is known.

---

## 2026-12-14 — Noisy rehearsal (3.6a) and the hardware choice, fixed before the run

### Setup

- **Device:** ibm_fez (Heron r2, 156 qubits), chosen from the three devices
  on our plan (fez, kingston, marrakesh) **before** any rehearsal result.
  The rehearsal uses `FakeFez`, a simulator with ibm_fez's wiring and a
  snapshot of its error rates (median CZ error 0.39%, readout error 0.76%).
- **Angles:** the seed=42 candidates from the 3.1 tuning, taken from the
  container (Kubernetes) run in `results/stage3_tuning.json`, the reference
  since 3.4. They give the same P(opt) as the local run.
- Transpiled with optimization_level=3, seed_transpiler=1234; 4000 shots,
  seed_simulator=1234 (`run_stage3_noisy.py`, ~25 s, reproducible).

### Numbers  (seed=42, 6 qubits, random: P(opt) = 1/64 = 1.56%, P(feas) = 17.2%)

| | p=1 | p=2 |
|---|---|---|
| Two-qubit gates, before → after transpiling | 22 → 32 CZ | 44 → 72 CZ |
| Transpiled depth | 94 | 185 |
| P(opt), exact | 6.97% | 9.07% |
| P(opt), noisy (hits / 4000) | 6.85% (274) | 7.45% (298) |
| 99% Wilson interval | [5.89, 7.95]% | [6.45, 8.59]% |
| P(feas), exact → noisy | 79.0% → 74.4% | 95.3% → 83.5% |

### Interpretation

1. **Noise costs p=2 more than p=1.** p=1 keeps almost all of its exact
   P(opt), while p=2 loses about a fifth. p=2 has more than twice as many
   CZ gates, and every gate adds error.
2. **p=2 still has the higher lower bound, but the intervals overlap.** The
   rule settles the choice. It does not show that p=2 is better on the chip.
3. **Both clear the success bar on the simulator**, with lower bounds about
   4× random. Real hardware is usually worse than a calibration snapshot,
   so this is not a prediction for 3.6b.

### Decision: the hardware run (3.6b), fixed now

| | |
|---|---|
| Device | ibm_fez |
| Instance | time-window, 6 targets, seed = 42 (optimum reward 17, one optimal state) |
| Depth | **p = 2** (higher lower 99% Wilson bound, as pre-registered) |
| Angles [γ1, γ2, β1, β2] | [0.368517, 0.990030, −0.539587, −0.273542], Hamiltonian divided by 22.5 |
| Transpile | optimization_level=3, seed_transpiler=1234 |
| Shots | 4000, **one** job, no error mitigation |
| Success | lower 99% Wilson bound of P(opt) > 1/64 = 1.56% |
| Secondary | P(feas) against 11/64 = 17.2%, same test |

The physical qubits are whatever the transpiler picks against ibm_fez's
calibration on the day; the rehearsal picked [123, 136, 141, 142, 143, 144]
on the snapshot. Whatever the result, it is reported next to the exact
and noisy-simulator values above.

---

## 2026-12-14 — Hardware result (3.6b): passes the pre-registered test, at half the simulated advantage

### The run

Exactly as fixed above, with one job: `dcg0b5dorb1c738vupp0` on ibm_fez, submitted
15:04 UTC and done within about a minute. Against the live calibration the circuit
transpiled to the same 72 CZ, depth 185, on the same qubits [123, 136, 141, 142, 143, 144]
as the rehearsal. No error mitigation. (`run_stage3_hardware.py --fetch`)

### Numbers  (seed=42, 6 qubits, p=2, 4000 shots)

| | Hardware | 99% Wilson CI | Noisy sim (FakeFez) | Exact | Random |
|---|---|---|---|---|---|
| P(opt) | 3.75% (150) | [3.05, 4.60]% | 7.45% | 9.07% | 1.56% |
| P(feas) | 81.5% (3261) | [79.9, 83.1]% | 83.5% | 95.3% | 17.2% |

**Pre-registered test: passed.** The lower bound of P(opt), 3.05%, is above 1/64 = 1.56%.
P(feas) passes the same test against 11/64.

### Where the probability went

| Schedule (qubit 0 on the right) | Reward | Hardware | Exact |
|---|---|---|---|
| 000001 | 9 | 27.1% | 21.0% |
| 000000 | 0 | 14.5% | 16.9% |
| 100001 | 14 | 10.7% | 7.3% |
| 000101 (optimum) | 17 | 3.75% | 9.07% |

### Interpretation

1. **The pipeline works on a real chip and beats random**, by the rule fixed in
   advance: P(opt) is about 2.4× random, P(feas) about 4.7×.
2. **The noisy simulator overestimated P(opt) by about 2×** (7.45% vs 3.75%), but
   predicted P(feas) well (83.5% vs 81.5%). Most shots are still valid schedules; the
   optimum lost weight mainly to other valid, lower-reward schedules.
3. **Checked and rejected: "qubits relax towards 0".** That would favour schedules
   with fewer 1s. The hardware has *more* 1s on average (1.44 vs 1.21 exact).
4. **Not plain depolarizing noise either.** Mixing the exact state with uniform noise
   strongly enough to explain that shift in 1s would still leave P(opt) near 8%.
5. **Hypothesis, not tested:** systematic (coherent) errors that the fake backend's
   calibration snapshot does not model, such as crosstalk, small rotation-angle errors,
   or error rates that changed since the snapshot. Such errors move probability
   between schedules instead of only flattening the distribution.

### What this does and does not show

It shows that the full chain (QUBO → Hamiltonian → tuned QAOA → transpile → real
device) produces a distribution clearly above random on a 6-qubit problem. It does not
show any advantage: the problem is solved exactly and instantly by dynamic programming.
The 12-qubit Stage 2 result (QAOA at most slightly better than random) remains the
main finding.

### Not done (on purpose)

- No second hardware job, no error mitigation re-run, no other p: the pre-registration
  allowed one job. Any of these would be a new, separately registered experiment.
