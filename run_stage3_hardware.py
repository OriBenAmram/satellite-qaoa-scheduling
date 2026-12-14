"""
Stage 3, item 3.6b (and 4.1) - the ONE run on real IBM Quantum hardware.

Everything about this run was fixed in docs/DECISIONS.md (2026-12-14) before
submitting: device ibm_fez, seed=42 instance, p=2, the tuned angles,
optimization_level=3, seed_transpiler=1234, 4000 shots, one job, no error
mitigation. Success = lower 99% Wilson bound of P(opt) above 1/64.

Three modes:

  python run_stage3_hardware.py            DRY RUN: connect, transpile against
                                           today's ibm_fez calibration, print
                                           the circuit size. Submits nothing.
  python run_stage3_hardware.py --submit   Submit the job ONCE and save its id.
                                           Refuses if a job id is already saved.
  python run_stage3_hardware.py --fetch    Download the result by its id,
                                           compute P(opt), P(feas) and the
                                           verdict (roadmap item 4.1).

The IBM key is read from the environment (IBM_QUANTUM_TOKEN,
IBM_QUANTUM_INSTANCE) or from the local .env file. It is never printed.
"""
import argparse
import json
import os
import sys
from datetime import datetime, timezone

import numpy as np
from qiskit.transpiler import generate_preset_pass_manager
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from hamiltonian import qubo_hamiltonian
from optimize import exact_probabilities
from qaoa_circuit import build_qaoa_circuit_from_hamiltonian
from qubo import build_time_window_qubo
from time_window_instance import make_time_window_instance
from run_stage3_tuning import classify_basis_states, scaled_hamiltonian
from run_stage3_noisy import circuit_cost, estimate, hits

# ---------------------------------------------------------------------------
# The pre-registered run (docs/DECISIONS.md, 2026-12-14) - do not change
# ---------------------------------------------------------------------------

BACKEND_NAME    = "ibm_fez"
P               = 2
SHOTS           = 4000
SEED_TRANSPILER = 1234
# [gamma1, gamma2, beta1, beta2] as recorded in DECISIONS.md (6 decimals)
RECORDED_ANGLES = [0.368517, 0.990030, -0.539587, -0.273542]

TUNING_PATH = os.path.join("results", "stage3_tuning.json")
NOISY_PATH  = os.path.join("results", "stage3_noisy.json")
JOB_PATH    = os.path.join("results", "stage3_hardware_job.json")
OUT_PATH    = os.path.join("results", "stage3_hardware.json")


# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------

def load_credentials() -> tuple[str, str]:
    """Token and instance from the environment (CI, Kubernetes) or from .env (laptop)."""
    env = {}
    if os.path.exists(".env"):
        for line in open(".env", encoding="utf-8-sig"):
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                env[k.strip()] = v
    token = os.environ.get("IBM_QUANTUM_TOKEN") or env.get("IBM_QUANTUM_TOKEN")
    instance = os.environ.get("IBM_QUANTUM_INSTANCE") or env.get("IBM_QUANTUM_INSTANCE")
    if not token or not instance:
        sys.exit("IBM_QUANTUM_TOKEN / IBM_QUANTUM_INSTANCE not set (environment or .env)")
    return token, instance


def build_problem() -> dict:
    """The seed=42 instance, its masks, and the p=2 circuit with the tuned angles."""
    with open(TUNING_PATH) as f:
        hw = json.load(f)["hardware"]
    params = np.array(hw["candidates"][str(P)]["optimal_params"])
    # Guard: the angles must be the ones written down before the run.
    assert np.allclose(params, RECORDED_ANGLES, atol=1e-6), "angles differ from DECISIONS.md"

    inst = make_time_window_instance(hw["n_targets"], seed=hw["seed"])
    H, scale = scaled_hamiltonian(qubo_hamiltonian(build_time_window_qubo(**inst)))
    assert np.isclose(scale, hw["scale"]), "Hamiltonian differs from the tuning run"
    feasible, optimal, best_reward = classify_basis_states(inst)

    qc = build_qaoa_circuit_from_hamiltonian(H, P)
    exact = exact_probabilities(qc, params)
    bound = qc.assign_parameters(params)
    bound.measure_all()
    return {"circuit": bound, "feasible": feasible, "optimal": optimal,
            "best_reward": best_reward, "params": params.tolist(),
            "exact": {"p_optimal": float(exact[optimal].sum()),
                      "p_feasible": float(exact[feasible].sum())}}


def transpile_for(backend, circuit):
    pm = generate_preset_pass_manager(optimization_level=3, backend=backend,
                                      seed_transpiler=SEED_TRANSPILER)
    isa = pm.run(circuit)
    info = {**circuit_cost(isa),
            "physical_qubits": sorted(isa.layout.initial_index_layout(filter_ancillas=True))}
    return isa, info


# ---------------------------------------------------------------------------
# Modes
# ---------------------------------------------------------------------------

def dry_run_or_submit(service, submit: bool) -> None:
    if submit and os.path.exists(JOB_PATH):
        sys.exit(f"{JOB_PATH} exists: the one hardware job was already submitted. "
                 f"Use --fetch. Not submitting again.")

    backend = service.backend(BACKEND_NAME)
    prob = build_problem()
    isa, info = transpile_for(backend, prob["circuit"])
    print(f"{BACKEND_NAME}: {info['two_qubit_gates']} two-qubit gates, depth {info['depth']}, "
          f"physical qubits {info['physical_qubits']}, pending jobs {backend.status().pending_jobs}")
    print(f"exact P(opt) = {100 * prob['exact']['p_optimal']:.2f}%  (random 1.56%)")

    if not submit:
        print("Dry run only: nothing submitted. Use --submit for the one real run.")
        return

    sampler = SamplerV2(mode=backend)
    # No error mitigation (pre-registered): keep it comparable to the noisy simulator.
    sampler.options.dynamical_decoupling.enable = False
    sampler.options.twirling.enable_gates = False
    sampler.options.twirling.enable_measure = False
    job = sampler.run([isa], shots=SHOTS)

    # Save the id IMMEDIATELY, so a second submission is blocked even if anything fails later.
    os.makedirs("results", exist_ok=True)
    with open(JOB_PATH, "w") as f:
        json.dump({"job_id": job.job_id(), "backend": BACKEND_NAME, "p": P, "shots": SHOTS,
                   "submitted_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                   "transpiled": info, "params": prob["params"]}, f, indent=2)
    print(f"SUBMITTED. job id {job.job_id()} saved to {JOB_PATH}. Fetch later with --fetch.")


def fetch(service) -> None:
    if not os.path.exists(JOB_PATH):
        sys.exit(f"No {JOB_PATH}: nothing has been submitted yet.")
    with open(JOB_PATH) as f:
        meta = json.load(f)

    job = service.job(meta["job_id"])
    status = str(job.status())
    if status != "DONE":
        print(f"job {meta['job_id']} status: {status}. Try again later.")
        return

    prob = build_problem()
    counts = job.result()[0].data.meas.get_counts()
    n = sum(counts.values())
    rand_opt, rand_feas = prob["optimal"].mean(), prob["feasible"].mean()
    o = estimate(hits(counts, prob["optimal"]), n, rand_opt)
    fz = estimate(hits(counts, prob["feasible"]), n, rand_feas)

    with open(NOISY_PATH) as f:
        noisy = json.load(f)["results"][str(P)]

    print(f"job {meta['job_id']} on {BACKEND_NAME}, {n} shots")
    for name, r, ex, ns in [("P(opt) ", o, prob["exact"]["p_optimal"], noisy["noisy_p_optimal"]),
                            ("P(feas)", fz, prob["exact"]["p_feasible"], noisy["noisy_p_feasible"])]:
        print(f"  {name}: hardware {100 * r['estimate']:6.2f}%  99% CI "
              f"[{100 * r['wilson_low']:.2f}, {100 * r['wilson_high']:.2f}]%   "
              f"noisy sim {100 * ns['estimate']:6.2f}%   exact {100 * ex:6.2f}%   "
              f"random {100 * r['random']:.2f}%")
    verdict = "SUCCESS" if o["low_above_random"] else "NOT ABOVE RANDOM"
    print(f"Pre-registered test (lower 99% bound of P(opt) > 1/64): {verdict}")

    with open(OUT_PATH, "w") as f:
        json.dump({"job": meta, "shots": n, "exact": prob["exact"],
                   "hardware_p_optimal": o, "hardware_p_feasible": fz,
                   "success": o["low_above_random"],
                   "top_bitstrings": sorted(counts.items(), key=lambda kv: -kv[1])[:10],
                   "counts": counts}, f, indent=2)
    print(f"Saved to {OUT_PATH}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--submit", action="store_true", help="submit the ONE hardware job")
    mode.add_argument("--fetch", action="store_true", help="download and evaluate the result")
    args = ap.parse_args()

    token, instance = load_credentials()
    service = QiskitRuntimeService(channel="ibm_quantum_platform", token=token, instance=instance)
    if args.fetch:
        fetch(service)
    else:
        dry_run_or_submit(service, submit=args.submit)


if __name__ == "__main__":
    main()
