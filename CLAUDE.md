# CLAUDE.md

Project by Ori Ben Amram and Yael Hozez. We are physics students learning quantum computing
through a satellite scheduling problem solved with QAOA on IBM Quantum hardware.

## Ground Rules

- **One file at a time.** Commit after each file, show what changed, and wait for "next".
- **No secrets in code.** API keys, tokens, and credentials live in `.env` or CI variables only — never in source files or logs.
- **Simulator first.** All tuning and iteration happens on the Qiskit Aer simulator. The real hardware run is the final step, done once.
- **Keep a classical reference.** Every QAOA result is compared against an exact classical solver so the comparison stays honest.
- **Ask before big changes.** Refactoring, restructuring, or anything that touches more than one file at a time needs confirmation first.
- **Code is for learning.** Keep it simple and commented — we are building understanding, not just output.

## Current Stage

**Complete (2026-12-14).** All roadmap stages are done, including the one hardware run
on ibm_fez (job `dcg0b5dorb1c738vupp0`, passed the pre-registered test). No further
hardware runs: that job was the only one. See `docs/ROADMAP.md` and `docs/DECISIONS.md`.
