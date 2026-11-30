import numpy as np
from scipy.optimize import minimize
from qiskit.primitives import StatevectorEstimator, StatevectorSampler

from hamiltonian import cost_hamiltonian
from qaoa_circuit import build_qaoa_circuit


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
