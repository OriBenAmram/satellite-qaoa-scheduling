import networkx as nx
from qiskit.circuit import QuantumCircuit, ParameterVector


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
