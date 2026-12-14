# Satellite Scheduling with QAOA

### Solving a satellite task-scheduling problem with the Quantum Approximate Optimization Algorithm (QAOA) on IBM Quantum hardware

![Satellite Scheduling](./assets/satellite-banner.png)

Created by Yael Hozez and Ori Ben Amram. We are physics students learning quantum computing
through a hands-on project.

---

## What we set out to do, and what we found

Satellites can only photograph a ground target while they pass over it, and they cannot do
everything at once. Choosing which targets to image is a scheduling problem. We wrote it as a
**QUBO** (a cost function over yes/no variables), turned that into a quantum Hamiltonian, and
solved it with **QAOA**, a short parameterized quantum circuit whose angles are tuned by a
classical optimizer. Every QAOA result is compared against an **exact classical solver** and
against **random guessing**, so it is clear what the quantum part actually adds.

**What we found, in plain language:**

- On our first, harder problem (3 satellites × 4 targets, 12 qubits), QAOA was barely better
  than random guessing. That is our main honest result.
- On a simpler problem (one satellite, targets with time windows), QAOA with a well-chosen
  starting point clearly beats random guessing, and its lead grows with problem size.
- A classical solver gets the exact answer instantly in every case. Nothing here is a quantum
  advantage. The project measures how QAOA behaves, it does not look for a win.

Probabilities below are **exact**: computed from the simulated quantum state, not estimated
from a limited number of measurements. P(opt) is the chance of measuring the best schedule,
and P(feas) is the chance of measuring any schedule that breaks no rule.

---

## Key results: single-satellite time-window problem (Stage 3, simulator)

One satellite passes over n targets. Each target can only be imaged in its own time window and
is worth a reward. Two targets conflict if their windows overlap or are too close for the
satellite to turn between them. One qubit per target: 1 = "image it".

We start QAOA from a **linear ramp**, angles that imitate a slow annealing schedule, and let
the optimizer refine them. The ramp size is chosen by lowest average energy, never by peeking
at P(opt).

### Tuning on 6 qubits (median of 5 instances)

| Method | P(feas) | P(opt) | P(opt) × random |
|---|---|---|---|
| Random guessing | 17.2% | 1.56% | 1.0 |
| QAOA p=1 | 78.4% | 5.8% | 3.7 |
| QAOA p=2 | 94.1% | 8.7% | 5.6 |
| QAOA p=3 | 95.2% | 15.5% | 9.9 |
| QAOA p=4 | 96.7% | 20.4% | 13.1 |
| Classical solver (exact) | 100% | 100% | — |

More layers (larger p) help steadily. QAOA almost always lands on a valid schedule, but the
probability is spread over several good schedules rather than concentrated on the best one.

### Size sweep at fixed depth p=2 (median of 5 instances per size)

| Qubits | QAOA P(opt) | Random P(opt) | × random | QAOA P(feas) | Random P(feas) |
|---|---|---|---|---|---|
| 6 | 8.75% | 1.56% | 5.6 | 94.1% | 17.2% |
| 8 | 5.38% | 0.78% | 7.0 | 91.3% | 11.7% |
| 10 | 1.73% | 0.098% | 17.7 | 86.1% | 6.3% |
| 12 | 0.73% | 0.024% | 30.0 | 81.5% | 3.4% |

![P(opt) vs number of qubits](docs/figures/size_sweep.png)

### Rehearsal on a simulated IBM chip (6 qubits, seed 42, 4000 shots)

Before the one real hardware run, we ran the circuit on a simulator that copies the error
rates of ibm_fez, the chip we will use.

| | Exact P(opt) | Noisy P(opt), 99% interval | CZ gates on chip |
|---|---|---|---|
| p=1 | 6.97% | 6.85% [5.89, 7.95] | 32 |
| p=2 | 9.07% | 7.45% [6.45, 8.59] | 72 |
| Random guessing | 1.56% | | |

Noise costs the deeper p=2 circuit about a fifth of its advantage, but both stay about 4× above
random. Following the rule we set in advance, p=2 goes to hardware, though the two intervals
overlap, so this does not show p=2 is better on the chip.

### Honest caveats

- **This problem is classically easy.** A textbook dynamic program solves it exactly and
  instantly. We use it because it is small enough for real hardware, not because QAOA could
  compete.
- **The lead over random grows, but P(opt) still decays exponentially.** At p=2 it shrinks
  about ×0.66 per extra qubit (random: ×0.5), while the classical solver stays at 100%.
- **The comparison with Stage 2 is not like-for-like.** At 12 qubits this problem gives
  0.73%, the Stage 2 problem gave 0.043%, but both the problem *and* the initialization
  (ramp vs random starts) differ, so we cannot say which one made the difference.
- **The 12-qubit Stage 2 result below remains our main honest finding.**

**Why is QAOA's success limited here?** See [the explanations at the bottom](#why-is-success-limited).

---

## Main finding: 3 satellites × 4 targets (Stage 2, 12 qubits)

Each satellite must image exactly one visible target, no target twice, and some satellite
pairs may not share a target. Only 2–14 of the 4096 bitstrings are valid schedules. QAOA was
run from 5 random starts per depth, keeping the start with the lowest average energy.

| Method (median of 5 instances) | P(feas) | P(opt) | P(opt) × random |
|---|---|---|---|
| Random guessing | 0.146% | 0.024% | 1.0 |
| QAOA p=1 | 0.424% | 0.017% | 0.7 |
| QAOA p=2 | 0.382% | 0.043% | 1.8 |
| QAOA p=3 | 0.371% | 0.053% | 2.2 |
| Classical solver (OR-Tools) | 100% | 100% | — |

QAOA is at most slightly better than random, with large swings between instances (0.02× to
35× random). Deeper circuits did not reliably reach lower energies, a sign that the optimizer
got stuck. An earlier shot-based run (25 starts, 2h49m) reached the same conclusion but was
dominated by measurement noise. Numbers for both are in [docs/DECISIONS.md](docs/DECISIONS.md).

---

## How to reproduce

```bash
pip install -r requirements.txt
python -m pytest -q              # 102 tests
python run_stage2_exact.py       # Stage 2, ~19 min
python run_stage3_tuning.py      # 6-qubit tuning, ~14 min
python run_stage3_sweep.py       # size sweep + chart, ~15 min
```

### The same run in a container, on Kubernetes

Our code is packed into a **Docker image**: one frozen environment with Python, Qiskit and
exact library versions. GitLab CI builds that image, runs the 102 tests inside it, and stores
it. A **Kubernetes Job** then runs the image on a cluster (here minikube, a one-machine
cluster on a laptop) until the script finishes. The hardware run will use the same path, so
it runs in exactly the environment we tested. The commands are at the top of
[k8s/qaoa-job.yaml](k8s/qaoa-job.yaml).

The 6-qubit tuning ran on the cluster in 13 minutes and gave the same results as a local
run. One honest detail: the files were not bit-identical. Several ramp sizes lead the
optimizer to the same final angles with energies equal to 4 decimals, so tiny rounding
differences between Windows and Linux decide which one is listed as "chosen". The angles,
P(feas) and P(opt) agree (p=4 within 0.15 percentage points). From here on the container run
is our reference.

The IBM Quantum key (`IBM_QUANTUM_TOKEN`, `IBM_QUANTUM_INSTANCE`) lives only in a local
`.env` and in protected GitLab CI variables, never in the code or the image.

---

## Project log

- **Nov 30**: Stage 1 done: QAOA on a 4-node Max-Cut graph, simulator, tests, CI green.
- **Nov 30**: Stage 2 pipeline built: instance → QUBO → Hamiltonian → QAOA → classical check.
- **Dec 1**: Stage 2 shot-based run (25 starts per depth, 2h49m): QAOA ≈ random, result dominated by shot noise.
- **Dec 1**: Switched to exact statevector probabilities: no noise, minutes instead of hours.
- **Dec 1**: Stage 2 on 5 instances: QAOA ≈ 2× random in the median, highly variable. Stage 2 closed.
- **Dec 1**: Decided the hardware run uses a 6-qubit single-satellite instance (seed 42), success criterion fixed in advance.
- **Dec 1**: Found that the mixer angle β must be negative in our circuit convention; with β > 0 the ramp anneals towards the *worst* state.
- **Dec 1**: 6-qubit tuning: P(opt) up to 20% at p=4 (13× random).
- **Dec 1**: Size sweep 6–12 qubits at p=2: lead over random grows from 5.6× to 30×, P(opt) still decays exponentially.
- **Dec 10**: Code packed into a Docker image; GitLab CI builds it, tests it inside, and pushes it to the registry.
- **Dec 14**: First Kubernetes Job (minikube): 6-qubit tuning in 13 min, same results as local up to rounding. Needed a numeric user id so Kubernetes can verify the container is not root.
- **Dec 14**: IBM Quantum key rotated and stored as a protected, masked GitLab CI variable and in a local `.env`; never in code.
- **Dec 14**: Noisy rehearsal on simulated ibm_fez: P(opt) 6.9% (p=1) and 7.5% (p=2) vs 1.6% random. Hardware run fixed in advance: ibm_fez, p=2, one job of 4000 shots.

---

## Roadmap and decisions

[docs/ROADMAP.md](docs/ROADMAP.md) has the full plan. [docs/DECISIONS.md](docs/DECISIONS.md) has every
decision with its numbers and reasoning.

---

## Why is success limited?

These are our best explanations. Unless we say a point was measured, treat it as a
**hypothesis** we have not proven.

**Few knobs for a huge distribution.** A QAOA circuit with p layers has only 2p angles. With
p=2 that is 4 numbers, which must shape the probabilities of 64 bitstrings (6 qubits) or 4096
(12 qubits). The circuit cannot put probability wherever it likes; it can only reach the
shapes that those few angles allow. *(The count is a fact; how much it limits us is a
hypothesis.)*

**The optimizer aims at the wrong target, slightly.** The optimizer minimizes the *average*
energy ⟨H⟩. We care about P(opt). A state spread over many good-but-not-best schedules can
have a low average energy and still a modest P(opt). *Observed:* at 6 qubits, P(feas) is
about 95% but P(opt) only about 9% (p=2). In Stage 2 one run had low energy and almost no
weight on the optimum.

**Valid schedules are few and scattered.** At 12 qubits only 3.4% (time-window problem) or
about 0.15% (Stage 2) of bitstrings are valid. QAOA's mixer flips one qubit at a time. In
Stage 2, every two valid schedules differ in at least two bits (moving a satellite to another
target means one bit off, one bit on), so the state must pass through penalized invalid
schedules in between. In the time-window problem, removing a target is a single flip that
stays valid. *Hypothesis:* this is part of why Stage 2 was so much harder.

**A fixed shallow circuit is a very short anneal.** The ramp makes QAOA a coarse, p-step
version of slowly morphing an easy Hamiltonian into the problem Hamiltonian. Slow enough
annealing finds the optimum, but the needed speed drops as problems grow. At fixed p=2 we
*observed* P(opt) falling about ×0.66 per added qubit. More layers help on the simulator (20%
at p=4 on 6 qubits) but cost depth on hardware.

**Real hardware adds noise that grows with depth.** On today's IBM devices:

- every two-qubit gate has a small error chance, and errors add up over the circuit;
- measurements are sometimes read wrong (readout error);
- a qubit can only interact directly with its neighbours on the chip, so distant
  interactions need extra SWAP gates, each built from three two-qubit gates.

Together these push the output towards uniform random guessing as the circuit gets deeper.
That is why the hardware run uses only 6 qubits and small p. *Observed on the noisy
simulator:* fitting the chip's wiring raised the CZ count from 44 to 72 at p=2, and P(opt)
dropped from 9.1% to 7.5%. The hardware run will show how much survives on the real chip.
