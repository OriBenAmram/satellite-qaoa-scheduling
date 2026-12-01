"""Tests for the Stage 3 single-satellite time-window problem."""
import itertools

import numpy as np
import pytest

from classical_solver import (brute_force_qubo, ortools_solve_time_windows,
                              weighted_interval_dp)
from hamiltonian import qubo_hamiltonian
from qubo import build_time_window_qubo
from time_window_instance import (is_feasible_tw, make_time_window_instance,
                                  windows_conflict)

SEEDS = [42, 0, 7, 99, 123]
SIZES = [6, 8, 10, 12]


# --- Instance ----------------------------------------------------------------

def test_instance_is_reproducible():
    a = make_time_window_instance(6, seed=42)
    b = make_time_window_instance(6, seed=42)
    assert np.array_equal(a["rewards"], b["rewards"])
    assert np.array_equal(a["windows"], b["windows"])
    assert a["conflicts"] == b["conflicts"]


def test_hardware_instance_is_fixed():
    # The seed=42, 6-target instance is the pre-registered hardware instance
    # (docs/DECISIONS.md). If this test fails, the generator changed and the
    # hardware comparison would no longer be against the same problem.
    inst = make_time_window_instance(6, seed=42)
    assert inst["rewards"].tolist() == [9, 5, 8, 7, 1, 5]
    assert inst["windows"].tolist() == [[5, 25], [24, 38], [33, 50],
                                        [36, 46], [38, 47], [40, 49]]
    assert len(inst["conflicts"]) == 11


@pytest.mark.parametrize("n", SIZES)
def test_instance_shapes_and_ranges(n):
    inst = make_time_window_instance(n, seed=0)
    assert inst["rewards"].shape == (n,)
    assert inst["windows"].shape == (n, 2)
    assert np.all((inst["rewards"] >= 1) & (inst["rewards"] <= 10))
    assert np.all(inst["windows"][:, 1] > inst["windows"][:, 0])     # end > start
    assert np.all(np.diff(inst["windows"][:, 0]) >= 0)               # sorted by start
    assert inst["D"] > inst["rewards"].max()                         # penalty dominates


@pytest.mark.parametrize("seed", SEEDS)
def test_conflicts_match_window_overlaps(seed):
    # Recompute every pair from the windows and compare with the stored list
    inst = make_time_window_instance(6, seed=seed)
    w, slew = inst["windows"], inst["slew"]
    expected = [(j, k) for j, k in itertools.combinations(range(6), 2)
                if windows_conflict(w[j, 0], w[j, 1], w[k, 0], w[k, 1], slew)]
    assert inst["conflicts"] == expected


def test_windows_conflict_rule():
    # Gap of exactly the slew time is allowed; one unit less is a conflict
    assert not windows_conflict(0, 10, 14, 20, slew=4)
    assert windows_conflict(0, 10, 13, 20, slew=4)
    assert windows_conflict(0, 10, 5, 20, slew=4)        # overlap


# --- QUBO --------------------------------------------------------------------

@pytest.mark.parametrize("seed", SEEDS)
def test_qubo_energy_equals_negative_reward_when_feasible(seed):
    inst = make_time_window_instance(6, seed=seed)
    Q = build_time_window_qubo(**inst)
    for k in range(2**6):
        x = np.array([(k >> b) & 1 for b in range(6)])
        if is_feasible_tw(x, inst):
            assert np.isclose(x @ Q @ x, -inst["rewards"] @ x)


@pytest.mark.parametrize("seed", SEEDS)
def test_qubo_minimum_is_feasible(seed):
    inst = make_time_window_instance(6, seed=seed)
    _, best = brute_force_qubo(build_time_window_qubo(**inst))
    assert all(is_feasible_tw(x, inst) for x in best)


def test_hamiltonian_diagonal_matches_qubo():
    # qubo_hamiltonian must give the same energy as x^T Q x for every bitstring
    inst = make_time_window_instance(6, seed=42)
    Q = build_time_window_qubo(**inst)
    H = qubo_hamiltonian(Q)
    diag = np.real(H.to_matrix(sparse=True).diagonal())
    for k in range(2**6):
        x = np.array([(k >> b) & 1 for b in range(6)])  # bit b of k = qubit b
        assert np.isclose(diag[k], x @ Q @ x)


# --- Classical solvers agree -------------------------------------------------

@pytest.mark.parametrize("n,seed", list(itertools.product(SIZES, SEEDS)))
def test_dp_ortools_bruteforce_agree(n, seed):
    inst = make_time_window_instance(n, seed=seed)
    r_dp, x_dp = weighted_interval_dp(**inst)
    r_or, x_or = ortools_solve_time_windows(**inst)
    e_bf, best_bf = brute_force_qubo(build_time_window_qubo(**inst))

    assert r_dp == r_or == -e_bf
    # Both solutions are feasible, earn the claimed reward, and are optimal states
    for x, r in [(x_dp, r_dp), (x_or, r_or)]:
        assert is_feasible_tw(x, inst)
        assert int(inst["rewards"] @ x) == r
        assert any(np.array_equal(x, b) for b in best_bf)
