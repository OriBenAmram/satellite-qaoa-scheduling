"""
Stage 2 enhanced runner - satellite scheduling QUBO on the simulator.

Experiments:
  - Uniform-random baseline  (3 seeds x 4096 shots)
  - Multi-start QAOA         (25 random x0 per p, p in {1,2,3})
  - Warm-start for p=3       (x0 interpolated from best p=2 params)
  - Penalty sweep            (A=C=D in {15,20,30,50}, p=2, 10 starts each)

All results are saved to results/stage2_full.json.
The printed summary table shows median / mean / max across starts so the
best-seed result is not presented as the typical outcome.
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from classical_solver import assignment_reward, ortools_solve
from hamiltonian import qubo_hamiltonian
from optimize import run_qaoa_hamiltonian
from qubo import build_qubo
from satellite_instance import make_instance

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

INSTANCE_SEED = 42
P_VALUES      = [1, 2, 3]
N_MULTISTART  = 25          # random x0 vectors per p value
BASELINE_SEEDS = [0, 1, 2]  # seeds for the uniform-random baseline
PENALTY_VALUES = [15, 20, 30, 50]  # A=C=D sweep (p=2, 10 starts each)
N_PENALTY_STARTS = 10
SHOTS         = 4096
MASTER_SEED   = 0           # seeds the x0 generator for reproducibility


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def bitstring_to_array(bs: str) -> np.ndarray:
    return np.array([int(c) for c in reversed(bs)], dtype=int)

def array_to_bitstring(x: np.ndarray) -> str:
    return "".join(str(b) for b in reversed(x))

def is_feasible(x: np.ndarray, inst: dict) -> bool:
    n_sat, n_tgt = inst["n_satellites"], inst["n_targets"]
    a = x.reshape(n_sat, n_tgt)
    if not np.all(a.sum(axis=1) == 1): return False
    if not np.all(a.sum(axis=0) <= 1): return False
    if np.any(a[~inst["visibility"]] != 0): return False
    for ci, ck in inst["conflicts"]:
        if np.any(a[ci] & a[ck]): return False
    return True

def metrics_from_counts(counts: dict, inst: dict, opt_reward: int, shots: int) -> dict:
    """P(feasible), P(opt), best feasible reward, top-bitstring feasibility."""
    n_feas = n_opt = 0
    best_r = None
    for bs, cnt in counts.items():
        x = bitstring_to_array(bs)
        if is_feasible(x, inst):
            n_feas += cnt
            r = assignment_reward(x, inst["rewards"], inst["n_satellites"], inst["n_targets"])
            if best_r is None or r > best_r:
                best_r = r
            if r == opt_reward:
                n_opt += cnt
    top_x = bitstring_to_array(max(counts, key=counts.get))
    return {
        "p_feasible_pct":    round(100 * n_feas / shots, 3),
        "p_optimal_pct":     round(100 * n_opt  / shots, 3),
        "best_feasible_r":   best_r,
        "top_feasible":      is_feasible(top_x, inst),
    }

def agg(values: list[float]) -> dict:
    """Median / mean / max over a list of floats."""
    arr = np.array(values, dtype=float)
    return {
        "median": round(float(np.median(arr)), 3),
        "mean":   round(float(np.mean(arr)),   3),
        "max":    round(float(np.max(arr)),     3),
    }

def multistart_stats(results: list[dict]) -> dict:
    """Aggregate metrics across a list of single-run result dicts."""
    pfeas = [r["p_feasible_pct"] for r in results]
    popt  = [r["p_optimal_pct"]  for r in results]
    best_r = max((r["best_feasible_r"] or 0) for r in results)
    top_feas_n = sum(1 for r in results if r["top_feasible"])
    return {
        "n_runs":        len(results),
        "p_feasible":    agg(pfeas),
        "p_optimal":     agg(popt),
        "best_r":        best_r,
        "top_feas_runs": top_feas_n,
    }


# ---------------------------------------------------------------------------
# Random baseline
# ---------------------------------------------------------------------------

def random_baseline(inst: dict, opt_reward: int, shots: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    n = inst["n_satellites"] * inst["n_targets"]
    counts = {}
    for _ in range(shots):
        bs = array_to_bitstring(rng.integers(0, 2, size=n))
        counts[bs] = counts.get(bs, 0) + 1
    return {"seed": seed, **metrics_from_counts(counts, inst, opt_reward, shots)}


# ---------------------------------------------------------------------------
# Single QAOA run
# ---------------------------------------------------------------------------

def single_qaoa(H, n_qubits: int, p: int, x0: np.ndarray,
                inst: dict, opt_reward: int, shots: int) -> dict:
    result = run_qaoa_hamiltonian(H, n_qubits=n_qubits, p=p,
                                  shots=shots, seed=0, x0=x0)
    m = metrics_from_counts(result["counts"], inst, opt_reward, shots)
    return {**m,
            "optimal_params": result["optimal_params"].tolist(),
            "expectation_value": round(result["expectation_value"], 4)}


# ---------------------------------------------------------------------------
# Multi-start
# ---------------------------------------------------------------------------

def run_multistart(H, n_qubits: int, p: int, inst: dict, opt_reward: int,
                   n_starts: int, shots: int, master_seed: int) -> list[dict]:
    rng = np.random.default_rng(master_seed)
    x0_list = [rng.uniform(0, 2 * np.pi, 2 * p) for _ in range(n_starts)]
    return [single_qaoa(H, n_qubits, p, x0, inst, opt_reward, shots)
            for x0 in x0_list]


# ---------------------------------------------------------------------------
# Warm start for p=3 from best p=2 params
# ---------------------------------------------------------------------------

def warm_x0_p3(params_p2: list[float]) -> np.ndarray:
    """
    Linearly interpolate 2 QAOA layers into 3.
    params_p2 = [g1, g2, b1, b2]  (gammas then betas)
    returns    [g1, (g1+g2)/2, g2, b1, (b1+b2)/2, b2]
    """
    g1, g2, b1, b2 = params_p2
    return np.array([g1, (g1 + g2) / 2, g2,
                     b1, (b1 + b2) / 2, b2])


# ---------------------------------------------------------------------------
# Penalty sweep (p=2, vary A=C=D)
# ---------------------------------------------------------------------------

def penalty_sweep(inst: dict, opt_reward: int, n_qubits: int,
                  penalty_values: list[float], n_starts: int,
                  shots: int, master_seed: int) -> list[dict]:
    rows = []
    for pen in penalty_values:
        inst_pen = {**inst, "A": float(pen), "C": float(pen), "D": float(pen)}
        Q_pen = build_qubo(**inst_pen)
        H_pen = qubo_hamiltonian(Q_pen)
        runs = run_multistart(H_pen, n_qubits, p=2, inst=inst_pen,
                              opt_reward=opt_reward, n_starts=n_starts,
                              shots=shots, master_seed=master_seed)
        s = multistart_stats(runs)
        rows.append({"penalty": pen, **s})
    return rows


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    t0 = time.time()
    inst = make_instance(seed=INSTANCE_SEED)
    n_qubits = inst["n_satellites"] * inst["n_targets"]
    Q = build_qubo(**inst)
    H = qubo_hamiltonian(Q)
    classical_reward, classical_assignment = ortools_solve(**inst)
    opt_r = int(classical_reward)

    print("=" * 65)
    print("  Stage 2 - full experiment suite")
    print("=" * 65)
    print(f"Instance seed={INSTANCE_SEED}  |  {n_qubits} qubits  "
          f"|  classical optimum = {opt_r}")
    print(f"Feasible bitstrings for this instance: ", end="")
    n_feas_total = sum(1 for k in range(2**n_qubits)
                       if is_feasible(
                           np.array([(k >> b) & 1 for b in range(n_qubits)]),
                           inst))
    print(f"{n_feas_total} / {2**n_qubits}")

    # --- Random baseline ----------------------------------------------------
    print(f"\nRandom baselines ({SHOTS} shots x {len(BASELINE_SEEDS)} seeds) ...")
    baselines = [random_baseline(inst, opt_r, SHOTS, s) for s in BASELINE_SEEDS]
    pfeas_rand = [b["p_feasible_pct"] for b in baselines]
    popt_rand  = [b["p_optimal_pct"]  for b in baselines]

    # --- Multi-start per p --------------------------------------------------
    multistart = {}
    best_p2_params = None
    for p in P_VALUES:
        print(f"Multi-start p={p}  ({N_MULTISTART} starts) ...", end="", flush=True)
        t1 = time.time()
        runs = run_multistart(H, n_qubits, p, inst, opt_r,
                              N_MULTISTART, SHOTS, MASTER_SEED)
        multistart[p] = runs
        print(f"  {time.time()-t1:.1f}s")
        # Track best p=2 params for warm start (highest P(opt), tie-break P(feas))
        if p == 2:
            best_run = max(runs,
                           key=lambda r: (r["p_optimal_pct"], r["p_feasible_pct"]))
            best_p2_params = best_run["optimal_params"]

    # --- Warm start p=3 -----------------------------------------------------
    print(f"Warm start p=3 (from best p=2 params) ...", end="", flush=True)
    x0_warm = warm_x0_p3(best_p2_params)
    warm_result = single_qaoa(H, n_qubits, p=3, x0=x0_warm,
                              inst=inst, opt_reward=opt_r, shots=SHOTS)
    print(f"  P(feas)={warm_result['p_feasible_pct']:.3f}%  "
          f"P(opt)={warm_result['p_optimal_pct']:.3f}%")

    # --- Penalty sweep ------------------------------------------------------
    print(f"Penalty sweep p=2  ({N_PENALTY_STARTS} starts x {len(PENALTY_VALUES)} values) ...",
          end="", flush=True)
    pen_rows = penalty_sweep(inst, opt_r, n_qubits, PENALTY_VALUES,
                             N_PENALTY_STARTS, SHOTS, MASTER_SEED)
    print("  done")

    # --- Summary table -------------------------------------------------------
    ms = {p: multistart_stats(multistart[p]) for p in P_VALUES}

    print("\n" + "=" * 80)
    print("  SUMMARY TABLE")
    print("=" * 80)
    H1 = f"{'Method':<35}  {'P(feas) med':>11}  {'P(feas) max':>11}  " \
         f"{'P(opt) med':>10}  {'P(opt) max':>10}  {'best_r':>6}"
    print(H1)
    print("-" * 80)

    # Random baselines
    for b in baselines:
        label = f"Random uniform (seed={b['seed']})"
        print(f"{label:<35}  {b['p_feasible_pct']:>10.3f}%  "
              f"{'  -':>11}  "
              f"{b['p_optimal_pct']:>9.3f}%  "
              f"{'  -':>10}  "
              f"{str(b['best_feasible_r'] or 'none'):>6}")

    # Random aggregate
    print(f"{'  -> random aggregate (n=3)':<35}  "
          f"{np.mean(pfeas_rand):>10.3f}%  {'  -':>11}  "
          f"{np.mean(popt_rand):>9.3f}%  {'  -':>10}  "
          f"{max(b['best_feasible_r'] or 0 for b in baselines):>6}")

    print("-" * 80)

    # QAOA multi-start
    for p in P_VALUES:
        s = ms[p]
        label = f"QAOA p={p} multi-start (n={s['n_runs']})"
        print(f"{label:<35}  "
              f"{s['p_feasible']['median']:>10.3f}%  "
              f"{s['p_feasible']['max']:>10.3f}%  "
              f"{s['p_optimal']['median']:>9.3f}%  "
              f"{s['p_optimal']['max']:>9.3f}%  "
              f"{str(s['best_r'] or 'none'):>6}")

    # Warm start
    label = f"QAOA p=3 warm-start (from p=2 best)"
    print(f"{label:<35}  "
          f"{warm_result['p_feasible_pct']:>10.3f}%  "
          f"{'  -':>11}  "
          f"{warm_result['p_optimal_pct']:>9.3f}%  "
          f"{'  -':>10}  "
          f"{str(warm_result['best_feasible_r'] or 'none'):>6}")

    print("-" * 80)
    print(f"{'Classical (OR-Tools)':<35}  "
          f"{'100.000%':>11}  {'100.000%':>11}  "
          f"{'100.000%':>10}  {'100.000%':>10}  "
          f"{opt_r:>6}")
    print("=" * 80)

    # --- Penalty sweep table ------------------------------------------------
    print(f"\nPenalty sweep (p=2, {N_PENALTY_STARTS} starts each)")
    print(f"  Note: safe bound is A > max_pair_reward = "
          f"{int(inst['rewards'].max()) * 2}; A=15 may be unsafe.")
    print(f"  {'A=C=D':>6}  {'P(feas) med':>11}  {'P(feas) max':>11}  "
          f"{'P(opt) med':>10}  {'P(opt) max':>10}  {'best_r':>6}")
    print("  " + "-" * 60)
    for row in pen_rows:
        s = row
        print(f"  {int(s['penalty']):>6}  "
              f"{s['p_feasible']['median']:>10.3f}%  "
              f"{s['p_feasible']['max']:>10.3f}%  "
              f"{s['p_optimal']['median']:>9.3f}%  "
              f"{s['p_optimal']['max']:>9.3f}%  "
              f"{str(s['best_r'] or 'none'):>6}")

    print(f"\nTotal runtime: {time.time() - t0:.1f}s")

    # --- Save JSON ----------------------------------------------------------
    os.makedirs("results", exist_ok=True)
    output = {
        "instance_seed":      INSTANCE_SEED,
        "n_feasible_total":   n_feas_total,
        "classical_reward":   opt_r,
        "baselines":          baselines,
        "multistart":         {str(p): multistart_stats(multistart[p]) for p in P_VALUES},
        "multistart_raw":     {str(p): multistart[p] for p in P_VALUES},
        "warm_start_p3":      {**warm_result, "x0": x0_warm.tolist()},
        "best_p2_params":     best_p2_params,
        "penalty_sweep":      pen_rows,
    }
    path = os.path.join("results", "stage2_full.json")
    with open(path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"Results saved: {path}")


if __name__ == "__main__":
    main()
