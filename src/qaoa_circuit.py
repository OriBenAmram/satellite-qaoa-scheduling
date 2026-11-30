import networkx as nx
from qiskit.circuit import QuantumCircuit, ParameterVector
from qiskit.quantum_info import SparsePauliOp


def build_qaoa_circuit(G: nx.Graph, p: int = 1) -> QuantumCircuit:
    """
    Build a QAOA circuit for Max-Cut with p cost/mixer layers.

    Parameters θ[0..p-1] are the cost angles (γ), θ[p..2p-1] are the
    mixer angles (β).  No measurements are added here — the caller adds
    them if needed (e.g. for sampling), or omits them for the Estimator.

    Circuit structure per layer k:
      Cost  : for each edge (u,v): CNOT(u,v) → Rz(-γ_k, v) → CNOT(u,v)
      Mixer : Rx(2β_k, i) on every qubit i
    """
    n = G.number_of_nodes()
    θ = ParameterVector("θ", 2 * p)  # θ[0..p-1]=gammas, θ[p..2p-1]=betas

    qc = QuantumCircuit(n)

    # Equal superposition — the starting point for all 2^n bitstrings
    qc.h(range(n))

    for k in range(p):
        gamma = θ[k]
        beta = θ[p + k]

        # Cost layer: encode edge weights as relative phases
        # exp(iγ ZZ/2) on each edge via CNOT–Rz–CNOT
        for u, v in G.edges():
            qc.cx(u, v)
            qc.rz(-gamma, v)
            qc.cx(u, v)

        # Mixer layer: rotate every qubit around X to mix amplitudes
        # exp(-iβ X) = Rx(2β)
        for i in range(n):
            qc.rx(2 * beta, i)

    return qc


def build_qaoa_circuit_from_hamiltonian(H: SparsePauliOp, p: int = 1) -> QuantumCircuit:
    """
    Build a QAOA circuit for an arbitrary SparsePauliOp cost Hamiltonian.

    Works for any Hamiltonian whose non-identity terms are single-Z or ZZ Paulis —
    which covers all QUBO Hamiltonians produced by qubo_hamiltonian().

    Cost layer: applies exp(-iγ H_C) term by term (Trotterized).
      - Single Z_i  term with coeff c → Rz(2cγ, i)
      - ZZ_{ij} term with coeff c → CNOT(i,j), Rz(2cγ, j), CNOT(i,j)
      - Identity term              → global phase, skipped

    Mixer layer: Rx(2β, i) on every qubit (same as the graph-based circuit).
    """
    n = H.num_qubits
    θ = ParameterVector("θ", 2 * p)

    # Pre-parse Hamiltonian terms once; skip identity terms (no gate needed)
    cost_terms = []  # list of (coeff: float, z_qubits: list[int])
    for pauli, coeff in zip(H.paulis, H.coeffs):
        # Pauli string is MSB-first (qubit n-1 ... qubit 0); reverse to get qubit indices
        label = pauli.to_label()
        z_qubits = [i for i, ch in enumerate(reversed(label)) if ch == "Z"]
        if z_qubits:
            cost_terms.append((float(coeff.real), z_qubits))

    qc = QuantumCircuit(n)
    qc.h(range(n))

    for k in range(p):
        gamma = θ[k]
        beta = θ[p + k]

        for c, z_qubits in cost_terms:
            if len(z_qubits) == 1:
                # exp(-iγ c Z_i) = Rz(2cγ, i)
                qc.rz(2.0 * c * gamma, z_qubits[0])
            elif len(z_qubits) == 2:
                # exp(-iγ c Z_i Z_j) via CNOT diagonalisation
                q0, q1 = z_qubits[0], z_qubits[1]
                qc.cx(q0, q1)
                qc.rz(2.0 * c * gamma, q1)
                qc.cx(q0, q1)

        for i in range(n):
            qc.rx(2 * beta, i)

    return qc
