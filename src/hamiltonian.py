import networkx as nx
import numpy as np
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


def qubo_hamiltonian(Q: np.ndarray) -> SparsePauliOp:
    """
    Convert an upper-triangular QUBO matrix Q into a SparsePauliOp.

    Uses the substitution x_i = (I - Z_i)/2  (spin variable z_i = +1 → x_i = 0,
    z_i = -1 → x_i = 1).  Substituting into x^T Q x:

      Diagonal Q_{ii} * x_i  =  Q_{ii}/2 * (I - Z_i)
      Off-diag  Q_{ij} * x_i * x_j  =  Q_{ij}/4 * (I - Z_i - Z_j + Z_i Z_j)

    The result is a sum of I, Z, and ZZ Pauli terms.  A constant offset (all I
    terms summed) is absorbed into the Hamiltonian; it does not affect which
    bitstring is optimal.

    Qiskit convention: qubit 0 is the rightmost character in a Pauli string.
    """
    n = Q.shape[0]
    terms = []

    def z_label(qubits):
        label = ["I"] * n
        for q in qubits:
            label[q] = "Z"
        return "".join(reversed(label))

    for i in range(n):
        for j in range(i, n):
            if abs(Q[i, j]) < 1e-12:
                continue
            if i == j:
                # Q_{ii} * x_i = Q_{ii}/2 * (I - Z_i)
                c = Q[i, i] / 2.0
                terms.append(SparsePauliOp("I" * n, coeffs=[c]))
                terms.append(SparsePauliOp(z_label([i]), coeffs=[-c]))
            else:
                # Q_{ij} * x_i * x_j = Q_{ij}/4 * (I - Z_i - Z_j + Z_i Z_j)
                c = Q[i, j] / 4.0
                terms.append(SparsePauliOp("I" * n, coeffs=[c]))
                terms.append(SparsePauliOp(z_label([i]), coeffs=[-c]))
                terms.append(SparsePauliOp(z_label([j]), coeffs=[-c]))
                terms.append(SparsePauliOp(z_label([i, j]), coeffs=[c]))

    return SparsePauliOp.sum(terms).simplify()
