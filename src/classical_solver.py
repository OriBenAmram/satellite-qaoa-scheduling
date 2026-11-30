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
