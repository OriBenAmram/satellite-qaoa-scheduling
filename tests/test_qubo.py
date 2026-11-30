import numpy as np
import pytest
from satellite_instance import make_instance
from qubo import build_qubo


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def qubo_energy(Q, x):
    """x^T Q x (Q is upper-triangular so this equals the full QUBO value)."""
    return float(x @ Q @ x)


def is_feasible(x, inst):
    """Return True iff bitstring x satisfies all scheduling constraints."""
    n_sat = inst["n_satellites"]
    n_tgt = inst["n_targets"]
    vis = inst["visibility"]
    assignment = x.reshape(n_sat, n_tgt)

    if not np.all(assignment.sum(axis=1) == 1):  # one target per satellite
        return False
    if not np.all(assignment.sum(axis=0) <= 1):  # at most one satellite per target
        return False
    if np.any(assignment[~vis] != 0):             # only visible targets
        return False
    for (ci, ck) in inst["conflicts"]:            # no same-target conflict
        if np.any(assignment[ci] & assignment[ck]):
            return False
    return True


def all_bitstrings(n):
    """Yield all 2^n bitstrings as int arrays."""
    for k in range(2 ** n):
        yield np.array([(k >> bit) & 1 for bit in range(n)], dtype=int)


# ---------------------------------------------------------------------------
# Shape / structure tests
# ---------------------------------------------------------------------------

def test_qubo_shape():
    inst = make_instance(seed=42)
    Q = build_qubo(**inst)
    assert Q.shape == (12, 12)


def test_qubo_upper_triangular():
    inst = make_instance(seed=42)
    Q = build_qubo(**inst)
    assert np.all(np.tril(Q, k=-1) == 0), "Q must be upper-triangular"


# ---------------------------------------------------------------------------
# Tiny instance: 1 satellite, 2 targets, hand-computed expected values
# ---------------------------------------------------------------------------

def test_tiny_instance_values():
    # 1 satellite, 2 targets, r=[5,3], all visible, no conflicts
    # One-hot: A*(x0+x1-1)^2 expands to -A*x0 - A*x1 + 2A*x0*x1  (+constant A)
    # Objective: -5*x0 - 3*x1
    # Combined diagonal: Q[0,0] = -(5+20) = -25,  Q[1,1] = -(3+20) = -23
    # Off-diagonal:       Q[0,1] = 2*20 = 40
    inst = {
        "rewards": np.array([[5, 3]]),
        "visibility": np.array([[True, True]]),
        "conflicts": [],
        "n_satellites": 1,
        "n_targets": 2,
        "A": 20,
        "C": 20,
        "D": 20,
    }
    Q = build_qubo(**inst)
    assert Q.shape == (2, 2)
    assert Q[0, 0] == pytest.approx(-25.0)
    assert Q[1, 1] == pytest.approx(-23.0)
    assert Q[0, 1] == pytest.approx(40.0)
    assert Q[1, 0] == pytest.approx(0.0)


def test_tiny_instance_optimal_bitstring():
    # Optimal: satellite images target 0 (reward 5 > 3), so x=(1,0)
    inst = {
        "rewards": np.array([[5, 3]]),
        "visibility": np.array([[True, True]]),
        "conflicts": [],
        "n_satellites": 1,
        "n_targets": 2,
        "A": 20,
        "C": 20,
        "D": 20,
    }
    Q = build_qubo(**inst)
    energies = {(x0, x1): qubo_energy(Q, np.array([x0, x1]))
                for x0 in (0, 1) for x1 in (0, 1)}
    best = min(energies, key=energies.get)
    assert best == (1, 0)


# ---------------------------------------------------------------------------
# Full instance: min-energy bitstring must be feasible
# ---------------------------------------------------------------------------

def test_min_energy_bitstring_is_feasible():
    inst = make_instance(seed=42)
    Q = build_qubo(**inst)
    n = inst["n_satellites"] * inst["n_targets"]

    best_energy = np.inf
    best_x = None
    for x in all_bitstrings(n):
        e = qubo_energy(Q, x)
        if e < best_energy:
            best_energy = e
            best_x = x.copy()

    assert is_feasible(best_x, inst), (
        f"Minimum-energy bitstring {best_x} is not feasible. "
        "Check that penalty weights exceed the maximum reward."
    )


def test_no_infeasible_bitstring_beats_best_feasible():
    inst = make_instance(seed=42)
    Q = build_qubo(**inst)
    n = inst["n_satellites"] * inst["n_targets"]

    best_feasible_energy = np.inf
    for x in all_bitstrings(n):
        if is_feasible(x, inst):
            best_feasible_energy = min(best_feasible_energy, qubo_energy(Q, x))

    assert best_feasible_energy < np.inf, "No feasible bitstring found — instance may be infeasible"

    for x in all_bitstrings(n):
        if not is_feasible(x, inst):
            assert qubo_energy(Q, x) >= best_feasible_energy, (
                f"Infeasible bitstring {x} has lower energy than the best feasible solution."
            )
