import numpy as np
from satellite_instance import make_instance
from qubo import build_qubo
from classical_solver import (
    brute_force_qubo,
    ortools_solve,
    decode_assignment,
    assignment_reward,
)


# ---------------------------------------------------------------------------
# Agreement between brute-force QUBO and OR-Tools
# ---------------------------------------------------------------------------

def test_brute_force_and_ortools_agree_on_reward():
    inst = make_instance(seed=42)
    Q = build_qubo(**inst)

    _, best_bitstrings = brute_force_qubo(Q)
    bf_reward = assignment_reward(
        best_bitstrings[0], inst["rewards"],
        inst["n_satellites"], inst["n_targets"],
    )

    or_reward, _ = ortools_solve(**inst)

    assert bf_reward == int(or_reward), (
        f"Brute-force reward {bf_reward} != OR-Tools reward {int(or_reward)}"
    )


# ---------------------------------------------------------------------------
# OR-Tools assignment structure
# ---------------------------------------------------------------------------

def test_ortools_assignment_shape():
    inst = make_instance(seed=42)
    _, assignment = ortools_solve(**inst)
    assert assignment.shape == (inst["n_satellites"], inst["n_targets"])


def test_ortools_each_satellite_assigned_exactly_once():
    inst = make_instance(seed=42)
    _, assignment = ortools_solve(**inst)
    np.testing.assert_array_equal(
        assignment.sum(axis=1),
        np.ones(inst["n_satellites"], dtype=int),
        err_msg="Each satellite must be assigned to exactly one target",
    )


def test_ortools_each_target_at_most_once():
    inst = make_instance(seed=42)
    _, assignment = ortools_solve(**inst)
    assert np.all(assignment.sum(axis=0) <= 1), (
        "Each target must be imaged by at most one satellite"
    )


def test_ortools_no_invisible_assignment():
    inst = make_instance(seed=42)
    _, assignment = ortools_solve(**inst)
    invisible = ~inst["visibility"]
    assert np.all(assignment[invisible] == 0), (
        "No satellite should be assigned to a target it cannot see"
    )


# ---------------------------------------------------------------------------
# decode_assignment and assignment_reward helpers
# ---------------------------------------------------------------------------

def test_decode_assignment_shape():
    x = np.array([1, 0, 0, 0,
                  0, 1, 0, 0,
                  0, 0, 1, 0], dtype=int)
    result = decode_assignment(x, n_satellites=3, n_targets=4)
    assert result.shape == (3, 4)
    assert result[0, 0] == 1
    assert result[1, 1] == 1
    assert result[2, 2] == 1


def test_assignment_reward_calculation():
    rewards = np.array([[3, 7, 2, 5],
                        [1, 4, 9, 6],
                        [8, 2, 3, 1]])
    # Assign sat0→target1 (7), sat1→target2 (9), sat2→target0 (8)  → reward = 24
    x = np.array([0, 1, 0, 0,
                  0, 0, 1, 0,
                  1, 0, 0, 0], dtype=int)
    assert assignment_reward(x, rewards, n_satellites=3, n_targets=4) == 24
