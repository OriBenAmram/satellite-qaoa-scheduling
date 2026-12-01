import itertools
import numpy as np


def build_qubo(
    rewards,
    visibility,
    conflicts,
    n_satellites: int,
    n_targets: int,
    A: float,
    C: float,
    D: float,
    **_,
) -> np.ndarray:
    """
    Build the upper-triangular QUBO matrix Q for the satellite scheduling problem.

    Variables are indexed as q = i * n_targets + j (satellite i, target j).
    The objective to minimise is x^T Q x + constant (the constant is 3*A and
    is not stored in Q; it does not affect which bitstring is optimal).

    Constraints encoded as penalties:
      A : one-hot per satellite  (Σ_j x_{i,j} = 1)
      A : capacity per target    (Σ_i x_{i,j} ≤ 1)
      C : invisible pairs        (x_{i,j} = 0 when visibility[i,j] is False)
      D : conflict pairs         (x_{i,j} * x_{k,j} = 0 for same target j)
    """
    n = n_satellites * n_targets
    Q = np.zeros((n, n), dtype=float)

    def idx(i, j):
        return i * n_targets + j

    # --- Objective: minimize negative reward ---
    for i in range(n_satellites):
        for j in range(n_targets):
            Q[idx(i, j), idx(i, j)] -= float(rewards[i, j])

    # --- One-hot per satellite: A * (Σ_j x_{i,j} - 1)^2 ---
    # Expands (using x^2 = x) to: A * (-Σ_j x_{i,j} + 2 Σ_{j<k} x_{i,j} x_{i,k}) + A
    for i in range(n_satellites):
        for j in range(n_targets):
            Q[idx(i, j), idx(i, j)] -= A
        for j, k in itertools.combinations(range(n_targets), 2):
            # j < k guaranteed by combinations → upper-triangular ✓
            Q[idx(i, j), idx(i, k)] += 2.0 * A

    # --- Capacity per target: A * Σ_j Σ_{i<k} x_{i,j} x_{k,j} ---
    for j in range(n_targets):
        for i, k in itertools.combinations(range(n_satellites), 2):
            a, b = idx(i, j), idx(k, j)
            # i < k → a = i*n_targets+j < k*n_targets+j = b ✓
            Q[a, b] += A

    # --- Visibility penalty: C * x_{i,j} for invisible (satellite, target) pairs ---
    for i in range(n_satellites):
        for j in range(n_targets):
            if not visibility[i, j]:
                Q[idx(i, j), idx(i, j)] += C

    # --- Conflict penalty: D * Σ_j x_{i,j} x_{k,j} for conflicting satellite pairs ---
    # Interpretation: conflicting satellites cannot image the SAME target simultaneously.
    # (Using same-target-only avoids making the problem infeasible when combined with
    # the one-hot constraint that requires every satellite to be assigned.)
    for (ci, ck) in conflicts:
        sat_lo, sat_hi = min(ci, ck), max(ci, ck)
        for j in range(n_targets):
            a = idx(sat_lo, j)
            b = idx(sat_hi, j)
            # sat_lo < sat_hi → a < b ✓
            Q[a, b] += D

    return Q


def build_time_window_qubo(
    rewards,
    conflicts,
    n_targets: int,
    D: float,
    **_,
) -> np.ndarray:
    """
    Build the upper-triangular QUBO matrix for the single-satellite
    time-window problem (Stage 3, see src/time_window_instance.py).

    Variable j is target j: x_j = 1 means "image target j".

    Minimise   x^T Q x  =  - sum_j r_j x_j  +  D * sum_{(j,k) conflict} x_j x_k

      Diagonal  Q_jj = -r_j   (reward; negative because we minimise)
      Off-diag  Q_jk = +D     for each conflicting pair j < k

    D > max reward means breaking a conflict always costs more than any
    single target can earn, so the minimum-energy state is always feasible.

    Unlike build_qubo there is no one-hot constraint (the satellite may image
    any number of targets), so there is no constant offset and far fewer
    penalty terms: one ZZ coupling per conflicting pair, nothing else.
    """
    Q = np.zeros((n_targets, n_targets), dtype=float)

    # --- Objective: minimise negative reward ---
    for j in range(n_targets):
        Q[j, j] -= float(rewards[j])

    # --- Conflict penalty: D * x_j x_k for each conflicting pair ---
    for j, k in conflicts:
        a, b = min(j, k), max(j, k)   # keep the matrix upper-triangular
        Q[a, b] += D

    return Q
