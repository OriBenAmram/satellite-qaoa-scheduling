![Satellite Scheduling with QAOA on IBM Quantum](docs/banner.png)

# Satellite Scheduling with QAOA

A 3-day project by **Ori Ben Amram** and **Yael**, exploring quantum optimization on a real
scheduling problem: given a set of satellites and ground targets, which satellite should image
which target? We formulate the assignment as a QUBO (Quadratic Unconstrained Binary
Optimization) problem, solve it with QAOA (Quantum Approximate Optimization Algorithm) on a
simulator through all development stages, and finish with a single run on real IBM Quantum
hardware to compare quantum and classical results honestly.

## Stage Plan

| Stage | Description |
|-------|-------------|
| 1 | QAOA on a tiny Max-Cut graph, simulator only |
| 2 | Satellite problem as QUBO (3 satellites × 4 targets), classical optimum + QAOA on simulator |
| 3 | Scale to 15–20 qubits, Docker, GitLab CI |
| 4 | One run on real IBM hardware (free Open Plan, job/batch mode — no sessions) |
| 5 | Comparison chart and honest write-up |

## Setup

```bash
# Clone
git clone <repo-url>
cd satellite-qaoa-scheduling

# Create and activate a virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## Running Stage 1

```bash
python src/stage1_maxcut_sim.py
```

Prints the QAOA result, brute-force optimum, and approximation ratio.

## API Keys

IBM Quantum credentials are **never committed**.  
Store them in a `.env` file (already in `.gitignore`) or export as environment variables:

```bash
export IBMQ_TOKEN=your_token_here
```

Never print tokens in CI logs — the pipeline reads them from masked CI/CD variables only.
