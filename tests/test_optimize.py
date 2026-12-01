import numpy as np
import pytest

from hamiltonian import qubo_hamiltonian
from maxcut import square_graph
from optimize import exact_probabilities, linear_ramp_x0, run_qaoa, run_qaoa_hamiltonian
from qaoa_circuit import build_qaoa_circuit_from_hamiltonian
from qubo import build_qubo, build_time_window_qubo
from satellite_instance import make_instance
from time_window_instance import make_time_window_instance


def test_qaoa_finds_optimal_cut():
    result = run_qaoa(square_graph(), p=1, shots=4096, seed=0)
    # The two optimal partitions of the 4-cycle (Qiskit: qubit 0 rightmost)
    assert result["top_bitstring"] in ("0101", "1010")


def test_qaoa_expectation_value():
    result = run_qaoa(square_graph(), p=1, shots=4096, seed=0)
    # p=1 QAOA on a 4-cycle achieves <H_C> = 3.0 (75% of the optimal cut of 4)
    assert result["expectation_value"] > 2.5


# --- Exact statevector probabilities (roadmap 2.6) ---------------------------

@pytest.fixture(scope="module")
def satellite_qaoa():
    """One p=1 QAOA run on the 12-qubit satellite QUBO (seed=42), shared by the tests below."""
    inst = make_instance(42)
    H = qubo_hamiltonian(build_qubo(**inst))
    result = run_qaoa_hamiltonian(H, n_qubits=12, p=1)
    return H, result


def test_probabilities_shape_and_normalisation(satellite_qaoa):
    _, result = satellite_qaoa
    P = result["probabilities"]
    # One probability per basis state, all non-negative, summing to 1
    assert P.shape == (2**12,)
    assert np.all(P >= 0)
    assert np.isclose(P.sum(), 1.0)


def test_probabilities_reproduce_expectation_value(satellite_qaoa):
    # H is diagonal in the computational basis, so <H> = sum_x P(x) * E(x).
    # If the probability indexing (qubit 0 = least significant bit) disagreed
    # with the Hamiltonian's ordering, this sum would not match the optimizer.
    H, result = satellite_qaoa
    energies = np.real(H.to_matrix(sparse=True).diagonal())
    assert np.isclose(result["probabilities"] @ energies, result["expectation_value"])


def test_probabilities_match_sampled_counts(satellite_qaoa):
    # The 4096-shot counts should roughly follow the exact distribution.
    # Check the most likely state: its sampled frequency should be close to
    # its exact probability (within 5 standard deviations of shot noise).
    _, result = satellite_qaoa
    P, counts = result["probabilities"], result["counts"]
    shots = sum(counts.values())
    k = int(np.argmax(P))
    label = format(k, "012b")  # Qiskit label: qubit 0 is the rightmost character
    freq = counts.get(label, 0) / shots
    sigma = np.sqrt(P[k] * (1 - P[k]) / shots)
    assert abs(freq - P[k]) < 5 * sigma


# --- Linear-ramp initialisation (roadmap 3.1e) --------------------------------

@pytest.mark.parametrize("p", [1, 2, 5])
def test_linear_ramp_shape(p):
    x0 = linear_ramp_x0(p, delta=1.0)
    gammas, betas = x0[:p], x0[p:]
    assert x0.shape == (2 * p,)
    assert np.all(gammas > 0) and np.all(betas < 0)   # beta < 0 for our mixer convention
    assert np.all(np.diff(gammas) > 0)                # cost strength ramps up
    assert np.all(np.diff(np.abs(betas)) < 0)         # mixer strength ramps down
    # gamma_k + |beta_k| = delta in every layer (one "time step" split between the two)
    assert np.allclose(gammas + np.abs(betas), 1.0)


def test_linear_ramp_anneals_towards_optimum():
    # Regression test for the beta sign: a long plain ramp (no optimiser) must
    # concentrate probability on the optimum. With the wrong sign it would
    # anneal towards the highest-energy state and P(opt) would go to ~0.
    inst = make_time_window_instance(6, seed=42)
    H = qubo_hamiltonian(build_time_window_qubo(**inst))
    energies = np.real(H.to_matrix(sparse=True).diagonal())
    k_opt = int(np.argmin(energies))

    p = 10
    # Rescale by the largest non-constant coefficient, as the Stage 3 runners do
    # (only changes the units of gamma, not which state is optimal)
    not_identity = [i for i, pl in enumerate(H.paulis) if pl.z.any() or pl.x.any()]
    H_scaled = H / np.max(np.abs(H.coeffs[not_identity]))
    qc = build_qaoa_circuit_from_hamiltonian(H_scaled, p)
    P = exact_probabilities(qc, linear_ramp_x0(p, delta=1.0))

    assert P[k_opt] > 5 / 64      # random guessing gives 1/64
    assert P @ energies < energies.mean()   # better than the uniform average
