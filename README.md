# Satellite Scheduling with QAOA

### Solving a satellite task-scheduling problem with the Quantum Approximate Optimization Algorithm (QAOA) on IBM Quantum hardware

![Satellite Scheduling](./assets/satellite-banner.png)

Created by Yael Hozez and Ori Ben Amram. We are physics students learning quantum computing
through a hands-on project. We model a satellite scheduling problem as a QUBO, solve it
with QAOA (first on a simulator, then once on real IBM Quantum hardware), and benchmark
every result honestly against exact classical solvers.

---

## Stage 2 Results — exact probabilities, five instances (item 2.6)

12-qubit satellite QUBO (3 satellites × 4 targets), instance seeds 42, 0, 7, 99, 123.
P(feas) and P(opt) are **exact**: |amplitude|² summed over the feasible / optimal basis
states of the final statevector, with no shot noise. For each (seed, p), QAOA is the start with the
lowest ⟨H⟩ out of 5 random starts, i.e. the one you would pick without knowing the answer.
Run with `python run_stage2_exact.py` (about 19 minutes).

### Median across the five instances

| Method | P(feas) | × random | P(opt) | × random |
|---|---|---|---|---|
| Random uniform (exact) | 0.146% | 1.00 | 0.024% | 1.00 |
| QAOA p=1 | 0.424% | 1.65 | 0.017% | 0.71 |
| QAOA p=2 | 0.382% | 2.42 | 0.043% | 1.78 |
| QAOA p=3 | 0.371% | 2.17 | 0.053% | 2.19 |
| Classical OR-Tools | 100% | — | 100% | — |

Brute force and OR-Tools agree on every optimum (22, 20, 23, 28, 26). Each instance has
one optimal state and 2–14 feasible states out of 4096.

### Interpretation

**QAOA is at most slightly better than random here, and far from classical.**

- The median gain over random is about 2×, but per-instance P(opt) ranges from 0.02× to
  35× random. Five instances are not enough to call that significant.
- The best single result, P(opt) = 0.86%, still needs about 116 shots on average to see
  the optimum once. OR-Tools solves the problem exactly in milliseconds.
- The optimizer is the bottleneck: for 4 of 5 seeds the best p=3 ⟨H⟩ is *higher* than the
  best p=2 ⟨H⟩, even though p=3 can represent every p=2 state. COBYLA gets stuck.
- Lower ⟨H⟩ does not reliably mean higher P(opt) when penalty terms dominate the energy.
  This supports the hypothesis we had after the shot-based run below.

Full numbers and reasoning: [docs/DECISIONS.md](docs/DECISIONS.md) (2026-12-01).

---

## Stage 2 Results, shot-based (item 2.5, superseded by 2.6)

Instance: seed=42, 4096 shots. 6 feasible bitstrings out of 4096.  
Classical optimum: reward = 22 (OR-Tools CP-SAT, exact).

### Summary table (25 COBYLA starts per p value)

| Method | P(feas) median | P(feas) max | P(opt) median | P(opt) max | Best reward |
|---|---|---|---|---|---|
| Random uniform (avg, n=3) | 0.154% | — | 0.016% | — | 22 |
| QAOA p=1 (n=25 starts) | 0.073% | 1.245% | 0.000% | 0.366% | 22 |
| QAOA p=2 (n=25 starts) | 0.122% | 3.589% | 0.000% | 0.806% | 22 |
| QAOA p=3 (n=25 starts) | 0.195% | 7.764% | 0.024% | 0.391% | 22 |
| Classical OR-Tools | 100% | — | 100% | — | 22 |

P(feas) = fraction of shots that satisfy all constraints.  
P(opt) = fraction of shots that return the optimal reward.

### Interpretation

**Classical OR-Tools is optimal. QAOA shows no advantage on this instance.**

The median P(feas) across 25 random starting points is at or below random sampling for
p=1 and p=2 (0.073% and 0.122% vs 0.154% random). With only ~6 feasible states out of
4096, the counts are 3–8 shots — statistically indistinguishable from random given shot
noise. The max-of-25 values look larger, but selecting the best of 25 runs inflates the
estimate.

The classical optimum (reward=22) is also occasionally reached by pure random sampling
(1 of 3 seeds found it), which further illustrates how low the bar is for P(opt) on this
instance.

One likely contributing factor (hypothesis, not proven): COBYLA minimizes expected energy
⟨H⟩, but we measure P(feas) and P(opt). An optimizer that lowers ⟨H⟩ does not
necessarily concentrate probability mass on feasible or optimal bitstrings, especially
with only 6 feasible states.

These results come from a single seeded instance (seed=42). Conclusions about QAOA
performance in general would require many instances.

---

## Project Log

| Date | Event |
|---|---|
| Nov 30 | Stage 1 complete: QAOA on 4-node Max-Cut, simulator, full test suite, CI green. |
| Nov 30 | Stage 2 pipeline built: instance → QUBO → Hamiltonian → QAOA → classical comparison. |
| Dec 1 | Stage 2 full run (25 starts/p, penalty sweep, warm start): QAOA ≈ random. Total runtime 2h49m. |
| Dec 1 | Decided to switch metrics to exact statevector probabilities (no shot noise, faster). |
| Dec 1 | Exact probabilities across 5 instances (19 min): QAOA ≈ 2× random in the median, highly variable; Stage 2 closed. |

---

## Roadmap

See [docs/ROADMAP.md](docs/ROADMAP.md) for the full plan.  
See [docs/DECISIONS.md](docs/DECISIONS.md) for the decision log with numbers.
