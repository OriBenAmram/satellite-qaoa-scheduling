import numpy as np
from ortools.sat.python import cp_model


def brute_force_qubo(Q: np.ndarray) -> tuple[float, list[np.ndarray]]:
    """
    Enumerate all 2^n bitstrings and return the minimum QUBO energy and all
    bitstrings that achieve it.

    Returns (min_energy, [optimal_bitstrings]).
    """
    n = Q.shape[0]
    best_energy = np.inf
    best_bitstrings = []

    for k in range(2 ** n):
        x = np.array([(k >> bit) & 1 for bit in range(n)], dtype=int)
        energy = float(x @ Q @ x)
        if energy < best_energy - 1e-9:
            best_energy = energy
            best_bitstrings = [x.copy()]
        elif abs(energy - best_energy) < 1e-9:
            best_bitstrings.append(x.copy())

    return best_energy, best_bitstrings


def ortools_solve(
    rewards,
    visibility,
    conflicts,
    n_satellites: int,
    n_targets: int,
    **_,
) -> tuple[float, np.ndarray]:
    """
    Solve the satellite scheduling problem exactly using OR-Tools CP-SAT.

    Constraints:
      - Each satellite images exactly one target.
      - Each target is imaged by at most one satellite.
      - Invisible (satellite, target) pairs are forbidden.
      - Conflicting satellite pairs cannot image the same target.

    Returns (max_reward, assignment_matrix) where assignment_matrix is
    an (n_satellites, n_targets) int array.
    """
    model = cp_model.CpModel()

    x = [[model.new_bool_var(f"x_{i}_{j}")
          for j in range(n_targets)]
         for i in range(n_satellites)]

    for i in range(n_satellites):
        model.add_exactly_one(x[i])

    for j in range(n_targets):
        model.add_at_most_one(x[i][j] for i in range(n_satellites))

    for i in range(n_satellites):
        for j in range(n_targets):
            if not visibility[i, j]:
                model.add(x[i][j] == 0)

    for (ci, ck) in conflicts:
        for j in range(n_targets):
            model.add(x[ci][j] + x[ck][j] <= 1)

    model.maximize(
        sum(int(rewards[i, j]) * x[i][j]
            for i in range(n_satellites)
            for j in range(n_targets))
    )

    solver = cp_model.CpSolver()
    status = solver.solve(model)

    assert status in (cp_model.OPTIMAL, cp_model.FEASIBLE), (
        "OR-Tools found no feasible solution — check instance constraints."
    )

    assignment = np.array(
        [[solver.value(x[i][j]) for j in range(n_targets)]
         for i in range(n_satellites)],
        dtype=int,
    )
    return float(solver.objective_value), assignment


def decode_assignment(
    bitstring: np.ndarray,
    n_satellites: int,
    n_targets: int,
) -> np.ndarray:
    """Reshape a flat binary vector into an (n_satellites, n_targets) matrix."""
    return bitstring.reshape(n_satellites, n_targets).copy()


def assignment_reward(bitstring: np.ndarray, rewards: np.ndarray,
                      n_satellites: int, n_targets: int) -> int:
    """Compute the total scheduling reward for a flat binary bitstring."""
    assignment = decode_assignment(bitstring, n_satellites, n_targets)
    return int(np.sum(rewards * assignment))


# ---------------------------------------------------------------------------
# Stage 3: single-satellite time-window problem
# ---------------------------------------------------------------------------

def weighted_interval_dp(rewards, windows, slew: int, **_) -> tuple[int, np.ndarray]:
    """
    Exact solution of weighted interval scheduling by dynamic programming.

    Two targets are compatible if one window ends at least `slew` before the
    other starts (same rule as windows_conflict in time_window_instance.py).

    Idea (the textbook algorithm):
      1. Sort targets by end time:  t_1, t_2, ..., t_n.
      2. For each t_j, let prev(j) be the last target in that order that
         finishes early enough to be compatible with t_j (end + slew <= start_j),
         or 0 if there is none.
      3. best(j) = the best total reward using only t_1..t_j.  Either we skip
         t_j, or we take it and add the best of everything compatible before it:
             best(j) = max( best(j-1),  r_j + best(prev(j)) ),   best(0) = 0
      4. best(n) is the optimum; walk the table backwards to recover which
         targets were chosen.

    Runs in O(n^2) here (O(n log n) with binary search; n is tiny, so we keep
    the simple loop). Returns (max_reward, x) where x[j] = 1 means target j
    (in the instance's original indexing) is imaged.
    """
    rewards = np.asarray(rewards)
    windows = np.asarray(windows)
    n = len(rewards)

    # 1. Sort by end time. order[m] = original index of the m-th target.
    order = np.argsort(windows[:, 1], kind="stable")
    start = windows[order, 0]
    end = windows[order, 1]
    r = rewards[order]

    # 2. prev[m] (1-based, 0 = none) = last earlier target compatible with target m
    prev = np.zeros(n + 1, dtype=int)
    for m in range(n):
        for i in range(m - 1, -1, -1):
            if end[i] + slew <= start[m]:
                prev[m + 1] = i + 1
                break

    # 3. Fill the table
    best = np.zeros(n + 1, dtype=int)
    for m in range(1, n + 1):
        best[m] = max(best[m - 1], r[m - 1] + best[prev[m]])

    # 4. Backtrack to recover the chosen targets
    x = np.zeros(n, dtype=int)
    m = n
    while m > 0:
        if r[m - 1] + best[prev[m]] >= best[m - 1]:   # taking target m is optimal
            x[order[m - 1]] = 1
            m = prev[m]
        else:                                          # skipping it is optimal
            m -= 1

    return int(best[n]), x


def ortools_solve_time_windows(rewards, conflicts, n_targets: int, **_) -> tuple[int, np.ndarray]:
    """
    Solve the time-window problem exactly with OR-Tools CP-SAT.

    One boolean per target; for every conflicting pair, at most one may be
    chosen. Maximise total reward. Returns (max_reward, x).
    """
    model = cp_model.CpModel()
    x = [model.new_bool_var(f"x_{j}") for j in range(n_targets)]

    for j, k in conflicts:
        model.add(x[j] + x[k] <= 1)

    model.maximize(sum(int(rewards[j]) * x[j] for j in range(n_targets)))

    solver = cp_model.CpSolver()
    status = solver.solve(model)
    assert status == cp_model.OPTIMAL, "OR-Tools did not prove optimality."

    chosen = np.array([solver.value(x[j]) for j in range(n_targets)], dtype=int)
    return int(solver.objective_value), chosen
