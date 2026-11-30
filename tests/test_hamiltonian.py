import itertools
import pytest
from qiskit.quantum_info import Statevector
from maxcut import square_graph, cut_size
from hamiltonian import cost_hamiltonian


G = square_graph()
H = cost_hamiltonian(G)
n = G.number_of_nodes()


@pytest.mark.parametrize("bits", list(itertools.product([0, 1], repeat=n)))
def test_hamiltonian_energy_matches_cut_size(bits):
    # Qiskit label: qubit 0 is rightmost, so reverse the tuple
    label = "".join(str(b) for b in reversed(bits))
    sv = Statevector.from_label(label)
    energy = sv.expectation_value(H).real
    assert abs(energy - cut_size(G, bits)) < 1e-10
