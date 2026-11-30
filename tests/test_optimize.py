from maxcut import square_graph
from optimize import run_qaoa


def test_qaoa_finds_optimal_cut():
    result = run_qaoa(square_graph(), p=1, shots=4096, seed=0)
    # The two optimal partitions of the 4-cycle (Qiskit: qubit 0 rightmost)
    assert result["top_bitstring"] in ("0101", "1010")


def test_qaoa_expectation_value():
    result = run_qaoa(square_graph(), p=1, shots=4096, seed=0)
    # p=1 QAOA on a 4-cycle achieves <H_C> = 3.0 (75% of the optimal cut of 4)
    assert result["expectation_value"] > 2.5
