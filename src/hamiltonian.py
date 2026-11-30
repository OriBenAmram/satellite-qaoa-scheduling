import networkx as nx
from qiskit.quantum_info import SparsePauliOp


def cost_hamiltonian(G: nx.Graph) -> SparsePauliOp:
    """
    Build the Max-Cut cost Hamiltonian as a SparsePauliOp.

    H_C = sum_{(u,v) in E} (I - Z_u Z_v) / 2

    For a computational basis state |x>, the eigenvalue equals the cut size,
    so maximising the cut is the same as maximising <x|H_C|x>.

    Qiskit convention: qubit 0 is the rightmost character in a Pauli string.
    """
    n = G.number_of_nodes()
    terms = []
    for u, v in G.edges():
        # Build ZZ string: 'I' everywhere except positions u and v
        label = ["I"] * n
        label[u] = "Z"
        label[v] = "Z"
        # Reverse because Qiskit puts qubit 0 on the right
        zz_str = "".join(reversed(label))
        terms.append(SparsePauliOp("I" * n, coeffs=[0.5]))
        terms.append(SparsePauliOp(zz_str, coeffs=[-0.5]))
    return SparsePauliOp.sum(terms).simplify()
