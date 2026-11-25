# Satellite Scheduling with QAOA

### Solving a satellite task-scheduling problem with the Quantum Approximate Optimization Algorithm (QAOA) on IBM Quantum hardware

![Satellite Scheduling](assets/satellite-banner.png)

Created by Yael Hozez and Ori Ben Amram. Our goal is to learn to work with several new tools (Kubernetes, GitLab CI, Docker and more), together with the Python libraries we want to master (Qiskit, NumPy, SciPy, OR-Tools). We are both physics students with a strong mathematical background, and we chose a topic that gets us hands-on with quantum computing and rests on solid mathematics.

In a nutshell: we model a satellite scheduling problem, deciding which satellite images which target, as a QUBO, a binary optimization problem that maps directly onto qubits. We solve it with QAOA, a hybrid quantum-classical algorithm, first on a simulator and then once on real IBM Quantum hardware. Every result is benchmarked against exact classical solvers, so the comparison stays honest.
