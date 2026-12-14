# Satellite Scheduling with QAOA

![Satellite Scheduling](./assets/satellite-banner.png)

**Can a quantum computer help a satellite decide what to photograph? We tried it on a real IBM
quantum chip and measured the answer honestly.**

By Yael Hozez and Ori Ben Amram, physics students learning quantum computing through a hands-on
project.

*How to read this page:* every section starts with a short plain-language part for everyone.
Click **▸ Deeper** to open the technical details.

## Contents

1. [The story in one minute](#the-story-in-one-minute)
2. [Quantum computing in 5 minutes](#quantum-computing-in-5-minutes)
3. [The problem: what to photograph](#the-problem-what-to-photograph)
4. [The method: QAOA](#the-method-qaoa)
5. [How we kept it honest](#how-we-kept-it-honest)
6. [Results](#results)
   - [The hard problem, 12 qubits](#the-hard-problem-12-qubits)
   - [The easier problem, 6 to 12 qubits](#the-easier-problem-6-to-12-qubits)
   - [On a real IBM quantum chip](#on-a-real-ibm-quantum-chip)
7. [Why it does not do better](#why-it-does-not-do-better)
8. [How we built it](#how-we-built-it)
9. [Run it yourself](#run-it-yourself)
10. [Project log](#project-log)

---

## The story in one minute

A satellite passes over several places it could photograph, but it cannot photograph them all:
some are visible at the same moment, and turning the camera takes time. Choosing the best set
is a puzzle. We wrote that puzzle for a quantum computer, ran it first on a simulator and then
on a real IBM quantum chip, and compared it with two references: **random guessing** and an
**ordinary computer** that solves it exactly.

**What we found:** the quantum method finds the best plan more often than guessing, even on
real hardware (3.75% of the time vs 1.6%). But an ordinary computer finds it **every time,
instantly**. This project measures how the quantum method behaves; it is not a quantum win.

![From ideal simulation to a real IBM chip](docs/figures/stage3_comparison.png)

---

## Quantum computing in 5 minutes

A normal **bit** is 0 or 1. A **qubit** can be in a *mix* of 0 and 1 at the same time
(superposition). With 6 qubits, the computer can hold all 2⁶ = 64 possible plans for our
satellite at once, each with its own "weight".

When you **measure**, the mix collapses and you get *one* plan, picked at random according to
the weights. So a quantum program does not print the answer; it makes good answers **more
likely** to come out. Running it 4000 times and counting shows how likely each plan is.

**Gates** are the operations that change the weights. Like waves, weights can add up or cancel
(interference), and a good circuit uses that to pile weight on the good plans.

Real chips are **noisy**: every gate has a small chance of error, and errors add up. Too many
gates, and the output looks like random guessing.

<details>
<summary><b>Deeper</b></summary>

- A qubit state is a|0⟩ + b|1⟩ with |a|² + |b|² = 1; |a|² is the probability of measuring 0.
  n qubits hold 2ⁿ such amplitudes, one per bitstring.
- We describe the puzzle as a **Hamiltonian** H: an "energy" for every bitstring, built from
  Pauli Z operators (Z gives +1 for bit 0 and −1 for bit 1). Lower energy means a better plan;
  the best plan is the lowest-energy state.
- The chip only runs a few native gates (on IBM Heron: CZ, RZ, SX, X), and each qubit can only
  interact with its neighbours. **Transpiling** rewrites our circuit to fit. Example from our
  run: 44 two-qubit gates became 72 CZ gates on the chip.

</details>

---

## The problem: what to photograph

One satellite, 6 targets. Each target can only be photographed in its own time window and is
worth some points. Two targets **conflict** if their windows overlap or are too close for the
satellite to turn between them. Goal: the set of targets with the most points and no conflict.

**Our example** (instance seed 42): rewards are 9, 5, 8, 7, 1, 5 points. The best plan is
**targets 0 and 2, worth 17 points**. Each target is one qubit (1 = "photograph it"), so this
plan is the bitstring `000101`, read right to left. Only 11 of the 64 bitstrings break no rule.

<details>
<summary><b>Deeper</b></summary>

- We write the puzzle as a **QUBO** (a cost over yes/no variables):
  minimize −Σ rⱼxⱼ + D·Σ₍conflicts₎ xⱼxₖ, with penalty D = 20 (larger than any reward, so
  breaking a rule never pays). Substituting xⱼ = (1 − Zⱼ)/2 turns it into the Hamiltonian
  (`src/qubo.py`, `src/hamiltonian.py`).
- This 6-target problem is *weighted interval scheduling*: a textbook dynamic program solves it
  exactly and instantly. We chose it because it is small enough for today's hardware.
- Our **first, harder problem** had 3 satellites × 4 targets = 12 qubits: each satellite
  images exactly one visible target, no target twice. Only 2 to 14 of the 4096 bitstrings are
  valid there.

</details>

---

## The method: QAOA

**QAOA** (Quantum Approximate Optimization Algorithm) is a short quantum circuit with a few
adjustable knobs (angles). An ordinary computer runs it, looks at how good the output is, turns
the knobs, and repeats until good plans come out as often as possible. The quantum part
explores; the classical part steers.

**Our example:** with p = 2 layers the circuit has just **4 knobs**, which must shape the
probabilities of all 64 plans.

<details>
<summary><b>Deeper</b></summary>

- Start in an equal mix of all plans. Each of the p layers applies a **cost step**
  exp(−iγH), which marks good plans with a phase, and a **mixer step** exp(−iβΣX), which lets
  weight flow between plans. The 2p angles (γ, β) are the knobs (`src/qaoa_circuit.py`).
- The classical optimizer (COBYLA) minimizes the average energy ⟨H⟩ (`src/optimize.py`).
- **Linear-ramp start:** instead of random angles, we start from a slow "annealing" schedule
  (cost strength ramps up, mixer ramps down), and the optimizer refines it from there.
- **A sign lesson:** in our circuit the mixer angle β must be negative. With β > 0 the ramp
  steers towards the *worst* plan. We now check every sign against a case with a known answer.

</details>

---

## How we kept it honest

Every quantum result is shown next to two references: **random guessing** (the floor) and an
**exact classical solver** (the ceiling). We also wrote down the success rule for the real-chip
run *before* running it, so we could not move the goalposts afterwards.

**Our example:** the rule was "the chance of the best plan must beat 1 in 64 (random
guessing), with 99% confidence". It was fixed on Dec 1 and checked on Dec 14.

<details>
<summary><b>Deeper</b></summary>

- On simulators we compute probabilities **exactly** from the quantum state, not from a limited
  number of shots. An early run based on shots was dominated by measurement noise.
- Settings are always chosen by lowest average energy, **never** by looking at P(opt), which
  would use the answer to tune the method.
- Shot-based results (noisy simulator, hardware) get a 99% **Wilson** confidence interval
  (`src/stats.py`).
- We report the median over several problem instances, not the best one. Every decision, with
  its numbers, is in [docs/DECISIONS.md](docs/DECISIONS.md).

</details>

---

## Results

P(opt) is the chance of measuring the best plan; P(feas) is the chance of measuring any plan
that breaks no rule.

### The hard problem, 12 qubits

On the 3-satellite problem, QAOA was **barely better than random guessing**, about 2× at best,
with big swings between instances. This is our main honest finding.

<details>
<summary><b>Deeper</b></summary>

| Median of 5 instances | P(feas) | P(opt) | P(opt) × random |
|---|---|---|---|
| Random guessing | 0.146% | 0.024% | 1.0 |
| QAOA p=3 | 0.371% | 0.053% | 2.2 |
| Classical solver | 100% | 100% | — |

Deeper circuits did not reliably reach lower energies: the optimizer got stuck. Full numbers
for p = 1, 2, 3 are in [docs/DECISIONS.md](docs/DECISIONS.md).

</details>

### The easier problem, 6 to 12 qubits

On the single-satellite problem, QAOA **clearly beats guessing**: on 6 qubits it finds the best
plan up to 20% of the time (13× random), and almost always returns a valid plan. As the problem
grows, the lead over guessing grows, but the chance itself still shrinks fast.

<details>
<summary><b>Deeper</b></summary>

![P(opt) vs number of qubits](docs/figures/size_sweep.png)

| Qubits (p=2) | QAOA P(opt) | Random P(opt) | × random |
|---|---|---|---|
| 6 | 8.75% | 1.56% | 5.6 |
| 12 | 0.73% | 0.024% | 30 |

P(opt) shrinks about ×0.66 per added qubit (random: ×0.5). On 6 qubits, more layers help:
P(opt) is 5.8% at p=1 and 20.4% at p=4. The comparison with the 12-qubit hard problem is not
like-for-like, because both the problem and the starting angles differ.

</details>

### On a real IBM quantum chip

We ran the 6-qubit problem once on **ibm_fez**, a 156-qubit IBM chip. The best plan came out
**3.75%** of the time, versus 1.6% for guessing, so it **passed** our pre-set test. That is
less than half of what the perfect simulator gives (9.1%), and half of what a simulator with
the chip's noise predicted (7.5%). See the chart at the top.

<details>
<summary><b>Deeper</b></summary>

- One job, 4000 shots, p = 2, no error mitigation. 99% interval for P(opt): [3.05, 4.60]%.
  P(feas) = 81.5% vs 17.2% random.
- Most shots were still valid plans, but weight moved from the best plan (17 points) to
  weaker valid ones: `000001` (9 points) came out 27% of the time vs 21% ideal.
- The noisy simulator predicted P(feas) well (83.5%) but overestimated P(opt) by about 2×.
- Before the run we compared p = 1 and p = 2 on the noisy simulator and picked p = 2 by the
  pre-set rule, although their intervals overlap. Details and the job ID are in
  [docs/DECISIONS.md](docs/DECISIONS.md).

</details>

---

## Why it does not do better

Four reasons, in plain words: the circuit has **few knobs** for many plans; the optimizer aims
at the **average** quality, not at the best plan; in the hard problem, valid plans are **rare
and far apart**; and on real chips, **noise** grows with every gate.

<details>
<summary><b>Deeper</b></summary>

These are our best explanations. Unless marked *measured*, treat them as hypotheses.

- **Few knobs.** p layers give 2p angles to shape 2ⁿ probabilities (4 knobs for 64 plans at
  p = 2). The circuit can only reach the shapes those angles allow.
- **Average vs best.** A state spread over many good-but-not-best plans can have a low
  average energy and still a modest P(opt). *Measured:* on 6 qubits, P(feas) ≈ 95% but
  P(opt) ≈ 9% (p = 2).
- **Scattered valid plans.** The mixer flips one qubit at a time. In the 12-qubit problem,
  any two valid plans differ in at least two bits, so the state must pass through penalized
  invalid plans. In the 6-target problem, dropping a target is one flip and stays valid.
- **A very short anneal.** QAOA with a ramp is a coarse, p-step version of slowly morphing
  one Hamiltonian into another; growing problems need slower morphing.
- **Noise.** *Measured:* fitting the chip raised p = 2 from 44 to 72 CZ gates, and P(opt)
  dropped from 9.1% to 7.5% (noisy simulator) and 3.75% (real chip).
- **Checked and rejected:** "qubits decay towards 0". That would favour plans with fewer 1s,
  but the chip gave *more* 1s on average (1.44 vs 1.21). We suspect systematic errors the
  simulator does not model (for example crosstalk or small angle errors). Not tested.

</details>

---

## How we built it

We worked in small steps over about two weeks: one file per commit, every step tested, a
simulator before any hardware, and an exact classical answer next to every quantum one.

| Stage | What we did | Key lesson |
|---|---|---|
| 0 | Refresher: gates, Pauli operators, QUBO, Qiskit | — |
| 1 | QAOA on a 4-node Max-Cut graph, simulator | The whole loop works on a toy problem |
| 2 | Satellite QUBO, 12 qubits, 5 instances | QAOA ≈ random; exact probabilities beat shot counts |
| 3 | 6-qubit problem, size sweep, Docker, CI, Kubernetes, noisy rehearsal, IBM run | Passed on hardware, at half the simulated advantage |
| 4–5 | Analysis, chart, this report | — |

<details>
<summary><b>Deeper</b></summary>

- **Tests:** 117 pytest tests check every piece against brute force or known answers.
- **Same environment everywhere:** a Docker image with pinned package versions. GitLab CI
  builds it, runs the tests inside it, and stores it. A Kubernetes Job
  ([k8s/qaoa-job.yaml](k8s/qaoa-job.yaml)) runs it on a cluster.
- **Secrets:** the IBM key lives only in a local `.env` and in protected GitLab CI variables.
- Full plan: [docs/ROADMAP.md](docs/ROADMAP.md). Every decision with its numbers:
  [docs/DECISIONS.md](docs/DECISIONS.md).

</details>

---

## Run it yourself

```bash
pip install -r requirements.txt
python -m pytest -q                  # 117 tests
python run_stage2_exact.py           # 12-qubit problem, ~19 min
python run_stage3_tuning.py          # 6-qubit tuning, ~14 min
python run_stage3_sweep.py           # size sweep + chart, ~15 min
python run_stage3_noisy.py           # noisy rehearsal on a simulated IBM chip, ~30 s
python run_stage3_hardware.py        # dry run against the real chip (needs an IBM key in .env)
python plot_stage3_comparison.py     # the chart at the top
```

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
- **Dec 14**: Hardware run on ibm_fez: P(opt) 3.75% (99% CI 3.05–4.60%) vs 1.56% random. Pre-registered test passed, at half the noisy simulator's value.
- **Dec 14**: Final chart and this README. Project complete.
