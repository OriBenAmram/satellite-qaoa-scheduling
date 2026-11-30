"""
Verify that qubo_hamiltonian(Q) produces a SparsePauliOp whose eigenvalues
on computational basis states match x^T Q x for all tested bitstrings.

Mapping: x_i = 1  ↔  qubit i in |1⟩ (spin -1 in Z basis)
         x_i = 0  ↔  qubit i in |0⟩ (spin +1 in Z basis)

Qiskit Statevector.from_label writes qubit n-1 leftmost and qubit 0 rightmost,
so for bitstring x = [x_0, ..., x_{n-1}] the label is built by reversing x.
"""
import numpy as np
import pytest
from qiskit.quantum_info import Statevector

from qubo import build_qubo
from hamiltonian import qubo_hamiltonian
from optimize import run_qaoa_hamiltonian


# ---------------------------------------------------------------------------
# Tiny instance: 1 satellite, 2 targets — all 4 states checked by hand
# ---------------------------------------------------------------------------

TINY_INST = {
    "rewards": np.array([[5, 3]]),
    "visibility": np.array([[True, True]]),
    "conflicts": [],
    "n_satellites": 1,
    "n_targets": 2,
    "A": 20,
    "C": 20,
    "D": 20,
}

# QUBO energies (see test_qubo.py for derivation):
# x=(0,0)→0, x=(1,0)→-25, x=(0,1)→-23, x=(1,1)→-8
TINY_CASES = [
    (np.array([0, 0]),  0.0),
    (np.array([1, 0]), -25.0),
    (np.array([0, 1]), -23.0),
    (np.array([1, 1]),  -8.0),
]


def qubit_label(x):
    """Convert binary array x to Qiskit state label (qubit 0 rightmost)."""
    return "".join(str(b) for b in reversed(x))


@pytest.mark.parametrize("x,expected_energy", TINY_CASES)
def test_tiny_eigenvalue_matches_qubo_energy(x, expected_energy):
    Q = build_qubo(**TINY_INST)
    H = qubo_hamiltonian(Q)
    ev = float(Statevector.from_label(qubit_label(x)).expectation_value(H).real)
    assert abs(ev - expected_energy) < 1e-9, (
        f"x={x}: Hamiltonian eigenvalue {ev} != QUBO energy {expected_energy}"
    )


def test_tiny_hamiltonian_num_qubits():
    Q = build_qubo(**TINY_INST)
    H = qubo_hamiltonian(Q)
    assert H.num_qubits == 2


# ---------------------------------------------------------------------------
# Full 12-qubit instance: sampled bitstrings
# ---------------------------------------------------------------------------

def _reference_energy(Q, x):
    return float(x @ Q @ x)


@pytest.mark.parametrize("seed", [0, 7, 42, 99])
def test_full_instance_eigenvalue_matches_qubo_energy(seed):
    """Random bitstrings: Hamiltonian eigenvalue must equal x^T Q x."""
    from satellite_instance import make_instance
    inst = make_instance(seed=42)  # fixed instance, vary only the bitstring seed
    Q = build_qubo(**inst)
    H = qubo_hamiltonian(Q)

    rng = np.random.default_rng(seed)
    n = Q.shape[0]
    for _ in range(5):
        x = rng.integers(0, 2, size=n)
        expected = _reference_energy(Q, x)
        actual = float(Statevector.from_label(qubit_label(x)).expectation_value(H).real)
        assert abs(actual - expected) < 1e-6, (
            f"x={x}: Hamiltonian eigenvalue {actual} != QUBO energy {expected}"
        )


# ---------------------------------------------------------------------------
# Integration test: run_qaoa_hamiltonian on the tiny instance
# (2 qubits → fast; just checks the pipeline runs and returns a sane result)
# ---------------------------------------------------------------------------

def test_run_qaoa_hamiltonian_tiny_instance():
    Q = build_qubo(**TINY_INST)
    H = qubo_hamiltonian(Q)

    result = run_qaoa_hamiltonian(H, n_qubits=2, p=1, shots=2048, seed=0)

    assert "top_bitstring" in result
    assert "expectation_value" in result
    # Both "01" (target 0, reward 5) and "10" (target 1, reward 3) are feasible.
    # p=1 COBYLA with a single x0 may land at either — both are valid.
    assert result["top_bitstring"] in ("01", "10"), (
        f"Expected a feasible single-assignment bitstring, got {result['top_bitstring']}"
    )
    # Expectation value should be clearly negative (better than the all-zero state at 0)
    assert result["expectation_value"] < -15
