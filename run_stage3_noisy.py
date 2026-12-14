"""
Stage 3, item 3.6a - noisy rehearsal before the one hardware run.

Question: how much of QAOA's advantage over random guessing survives the
noise of a real IBM chip? We answer it on a NOISY SIMULATOR first, so the
single hardware run (3.6b) holds no surprises in the setup.

Steps, for each hardware candidate p = 1 and p = 2 (seed=42, 6 qubits):
  1. Rebuild the circuit with the angles already tuned in 3.1 (read from
     results/stage3_tuning.json - the container run, our reference).
  2. TRANSPILE it for the chip: rewrite it in the chip's native gates
     (CZ, RZ, SX, X) and its wiring (a qubit can only talk to neighbours).
     optimization_level=3 = the transpiler's strongest simplification.
  3. Run 4000 shots on FakeFez: a simulator that copies ibm_fez's layout
     and measured error rates (gate errors, readout errors, decoherence).
  4. Count how often the optimal / a feasible schedule came out and give
     99% Wilson confidence intervals (src/stats.py).

Pre-registered rule (docs/DECISIONS.md, 2026-12-01): hardware uses the p
whose noisy P(opt) has the HIGHER LOWER 99% Wilson bound.
Device fixed in advance: ibm_fez (rehearsal on FakeFez).

Results: results/stage3_noisy.json
"""
import json
import os
import sys

import numpy as np
from qiskit.transpiler import generate_preset_pass_manager
from qiskit_ibm_runtime import SamplerV2
from qiskit_ibm_runtime.fake_provider import FakeFez

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from hamiltonian import qubo_hamiltonian
from optimize import exact_probabilities
from qaoa_circuit import build_qaoa_circuit_from_hamiltonian
from qubo import build_time_window_qubo
from stats import wilson_interval
from time_window_instance import make_time_window_instance
# Same helpers as the tuning run, so the circuit is exactly the tuned one.
from run_stage3_tuning import classify_basis_states, scaled_hamiltonian

# ---------------------------------------------------------------------------
# Configuration (all fixed before looking at any noisy result)
# ---------------------------------------------------------------------------

TUNING_PATH = os.path.join("results", "stage3_tuning.json")
OUT_PATH    = os.path.join("results", "stage3_noisy.json")
SHOTS       = 4000
CONFIDENCE  = 0.99
SEED        = 1234          # transpiler + simulator seed -> reproducible run


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def chip_error_summary(backend) -> dict:
    """Median CZ (two-qubit gate) error and readout error of the chip, for context."""
    t = backend.target
    cz = [p.error for p in t["cz"].values() if p is not None and p.error is not None]
    ro = [p.error for p in t["measure"].values() if p is not None and p.error is not None]
    return {"median_cz_error": float(np.median(cz)), "median_readout_error": float(np.median(ro))}


def circuit_cost(qc) -> dict:
    """Size of a circuit: total depth, number of two-qubit gates, two-qubit depth."""
    is_2q = lambda instr: instr.operation.num_qubits == 2 and instr.operation.name != "barrier"
    return {
        "depth": qc.depth(),
        "two_qubit_gates": sum(1 for instr in qc.data if is_2q(instr)),
        "two_qubit_depth": qc.depth(is_2q),
    }


def hits(counts: dict, mask: np.ndarray) -> int:
    """
    How many shots landed on a basis state where mask is True.
    Qiskit bitstrings have qubit 0 on the RIGHT, so int(bitstring, 2) is
    exactly the basis-state index used by exact_probabilities and the masks.
    """
    return sum(c for bits, c in counts.items() if mask[int(bits, 2)])


def estimate(k: int, n: int, baseline: float) -> dict:
    lo, hi = wilson_interval(k, n, CONFIDENCE)
    return {"hits": k, "estimate": k / n, "wilson_low": lo, "wilson_high": hi,
            "random": float(baseline), "low_above_random": bool(lo > baseline)}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    with open(TUNING_PATH) as f:
        hw = json.load(f)["hardware"]

    # Rebuild the instance and the scaled Hamiltonian exactly as in tuning.
    inst = make_time_window_instance(hw["n_targets"], seed=hw["seed"])
    n = inst["n_targets"]
    H, scale = scaled_hamiltonian(qubo_hamiltonian(build_time_window_qubo(**inst)))
    assert np.isclose(scale, hw["scale"]), "Hamiltonian differs from the tuning run"
    feasible, optimal, best_reward = classify_basis_states(inst)
    rand_opt, rand_feas = optimal.mean(), feasible.mean()

    backend = FakeFez()
    errors = chip_error_summary(backend)
    pm = generate_preset_pass_manager(optimization_level=3, backend=backend,
                                      seed_transpiler=SEED)
    sampler = SamplerV2(mode=backend)              # same interface as real hardware
    sampler.options.simulator.seed_simulator = SEED

    print("=" * 78)
    print(f"  3.6a noisy rehearsal | {backend.name} | seed={hw['seed']} | {n} qubits | "
          f"{SHOTS} shots")
    print(f"  chip: median CZ error {100 * errors['median_cz_error']:.2f}%, "
          f"median readout error {100 * errors['median_readout_error']:.2f}%")
    print(f"  optimum reward {best_reward}; random: P(opt)={100 * rand_opt:.2f}%, "
          f"P(feas)={100 * rand_feas:.2f}%")
    print("=" * 78)

    results = {}
    for p_str, cand in hw["candidates"].items():
        p = int(p_str)
        params = np.array(cand["optimal_params"])
        qc = build_qaoa_circuit_from_hamiltonian(H, p)

        # Exact (noise-free) values, recomputed as a check on the stored ones.
        P = exact_probabilities(qc, params)
        assert np.isclose(P[optimal].sum(), cand["p_optimal"]), "angles do not reproduce tuning"

        # Bind angles, add measurements, transpile for the chip.
        bound = qc.assign_parameters(params)
        bound.measure_all()
        isa = pm.run(bound)

        counts = sampler.run([isa], shots=SHOTS).result()[0].data.meas.get_counts()

        res = {
            "p": p,
            "logical_circuit": circuit_cost(bound.remove_final_measurements(inplace=False)),
            "transpiled_circuit": circuit_cost(isa),
            "physical_qubits": sorted(isa.layout.initial_index_layout(filter_ancillas=True)),
            "exact": {"p_optimal": float(P[optimal].sum()), "p_feasible": float(P[feasible].sum())},
            "noisy_p_optimal": estimate(hits(counts, optimal), SHOTS, rand_opt),
            "noisy_p_feasible": estimate(hits(counts, feasible), SHOTS, rand_feas),
            "top_bitstrings": sorted(counts.items(), key=lambda kv: -kv[1])[:5],
        }
        results[p] = res

        o, fz = res["noisy_p_optimal"], res["noisy_p_feasible"]
        print(f"\np={p}  angles={np.round(params, 3).tolist()}")
        print(f"  circuit: {res['logical_circuit']['two_qubit_gates']} two-qubit gates before "
              f"transpiling -> {res['transpiled_circuit']['two_qubit_gates']} CZ after "
              f"(depth {res['transpiled_circuit']['depth']}), physical qubits "
              f"{res['physical_qubits']}")
        print(f"  P(opt):  exact {100 * res['exact']['p_optimal']:6.2f}%   noisy "
              f"{100 * o['estimate']:6.2f}%  99% CI [{100 * o['wilson_low']:.2f}, "
              f"{100 * o['wilson_high']:.2f}]%   random {100 * rand_opt:.2f}%")
        print(f"  P(feas): exact {100 * res['exact']['p_feasible']:6.2f}%   noisy "
              f"{100 * fz['estimate']:6.2f}%  99% CI [{100 * fz['wilson_low']:.2f}, "
              f"{100 * fz['wilson_high']:.2f}]%   random {100 * rand_feas:.2f}%")

    # Pre-registered choice: higher LOWER Wilson bound on noisy P(opt).
    chosen = max(results, key=lambda p: results[p]["noisy_p_optimal"]["wilson_low"])
    print("\n" + "-" * 78)
    print(f"Chosen for hardware (higher lower 99% bound on noisy P(opt)): p = {chosen}")
    print(f"On the noisy simulator, lower bound above random: "
          f"{results[chosen]['noisy_p_optimal']['low_above_random']}")

    os.makedirs("results", exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump({"config": {"backend": backend.name, "shots": SHOTS, "confidence": CONFIDENCE,
                              "seed": SEED, "optimization_level": 3,
                              "instance_seed": hw["seed"], "n_targets": n},
                   "chip_errors": errors,
                   "random": {"p_optimal": float(rand_opt), "p_feasible": float(rand_feas)},
                   "results": results, "chosen_p": chosen}, f, indent=2)
    print(f"Saved to {OUT_PATH}")


if __name__ == "__main__":
    main()
