import numpy as np
from scipy.optimize import minimize
from qiskit.primitives import StatevectorEstimator, StatevectorSampler
from qiskit.quantum_info import SparsePauliOp, Statevector

from hamiltonian import cost_hamiltonian
from qaoa_circuit import build_qaoa_circuit, build_qaoa_circuit_from_hamiltonian


def exact_probabilities(qc, params) -> np.ndarray:
    """
    Exact measurement probabilities of the QAOA state, with no shot noise.

    Binds the angles into the (measurement-free) circuit, computes the final
    statevector |psi>, and returns |<x|psi>|^2 for every basis state x.

    The array has length 2**n. Index k is the basis state whose Qiskit
    bitstring label is format(k, f"0{n}b"), i.e. qubit 0 is the least
    significant bit (the rightmost character), the same convention as `counts`.
    """
    bound = qc.assign_parameters(params)
    return Statevector(bound).probabilities()


def run_qaoa(G, p: int = 1, shots: int = 4096, seed: int = 0) -> dict:
    """
    Optimize QAOA angles with COBYLA, then sample the final circuit.

    Returns a dict with:
      optimal_params     - best (gamma, beta, ...) found by the optimizer
      expectation_value  - <H_C> at those angles (higher = better cut)
      counts             - {bitstring: count} from the final measurement
      top_bitstring      - most frequently measured bitstring
    """
    H = cost_hamiltonian(G)
    qc = build_qaoa_circuit(G, p)

    estimator = StatevectorEstimator()

    def cost(params):
        # StatevectorEstimator returns the exact expectation value (no shots)
        result = estimator.run([(qc, H, params)]).result()
        return -result[0].data.evs  # negate: scipy minimises, we want to maximise

    opt = minimize(
        cost,
        x0=np.full(2 * p, 0.5),  # fixed start → deterministic run
        method="COBYLA",
        options={"maxiter": 1000},
    )

    optimal_params = opt.x
    expectation_value = float(-opt.fun)

    # Sample the optimised circuit to get the probability distribution
    qc_meas = qc.copy()
    qc_meas.measure_all()

    sampler = StatevectorSampler(seed=seed)
    sample_result = sampler.run([(qc_meas, optimal_params, shots)]).result()
    counts = sample_result[0].data.meas.get_counts()
    top_bitstring = max(counts, key=counts.get)

    return {
        "optimal_params": optimal_params,
        "expectation_value": expectation_value,
        "counts": counts,
        "top_bitstring": top_bitstring,
    }


def run_qaoa_hamiltonian(
    H: SparsePauliOp,
    n_qubits: int,
    p: int = 1,
    shots: int = 4096,
    seed: int = 0,
    x0: np.ndarray = None,
) -> dict:
    """
    Optimize QAOA angles for an arbitrary cost Hamiltonian, then sample.

    Identical pipeline to run_qaoa but accepts a pre-built SparsePauliOp
    instead of a graph, so it works for any QUBO-derived Hamiltonian.

    Returns the same dict as run_qaoa:
      optimal_params, expectation_value, counts, top_bitstring,
    plus:
      probabilities      - exact |amplitude|^2 for all 2**n basis states
                           (see exact_probabilities for the index convention)
    """
    if x0 is None:
        x0 = np.full(2 * p, 0.5)

    qc = build_qaoa_circuit_from_hamiltonian(H, p)
    estimator = StatevectorEstimator()

    def cost(params):
        result = estimator.run([(qc, H, params)]).result()
        # QUBO minimises: good solutions have negative Hamiltonian eigenvalues,
        # so return the value directly (unlike Max-Cut which negates to maximise).
        return result[0].data.evs

    opt = minimize(
        cost,
        x0=x0,
        method="COBYLA",
        options={"maxiter": 1000},
    )
    optimal_params = opt.x
    expectation_value = float(opt.fun)

    # Exact probabilities from the statevector: lets us compute P(feasible)
    # and P(optimal) precisely instead of estimating them from a few shots.
    probabilities = exact_probabilities(qc, optimal_params)

    qc_meas = qc.copy()
    qc_meas.measure_all()
    sampler = StatevectorSampler(seed=seed)
    sample_result = sampler.run([(qc_meas, optimal_params, shots)]).result()
    counts = sample_result[0].data.meas.get_counts()
    top_bitstring = max(counts, key=counts.get)

    return {
        "optimal_params": optimal_params,
        "expectation_value": expectation_value,
        "counts": counts,
        "top_bitstring": top_bitstring,
        "probabilities": probabilities,
    }
