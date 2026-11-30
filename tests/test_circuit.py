from maxcut import square_graph
from qaoa_circuit import build_qaoa_circuit


def test_circuit_qubit_count():
    qc = build_qaoa_circuit(square_graph(), p=1)
    assert qc.num_qubits == 4


def test_circuit_parameter_count_p1():
    qc = build_qaoa_circuit(square_graph(), p=1)
    assert len(qc.parameters) == 2


def test_circuit_parameter_count_p2():
    qc = build_qaoa_circuit(square_graph(), p=2)
    assert len(qc.parameters) == 4
