"""
Stage 3 problem: one satellite, n ground targets, time-window conflicts.

The story
---------
A single satellite flies over n ground targets during one pass. Target j can
only be imaged inside its time window [start_j, end_j] and is worth reward r_j.
The satellite may image as many targets as it likes, with one rule: it cannot
image two targets whose windows overlap, or whose windows are so close that it
has no time to turn ("slew") from one to the other.

Binary variable x_j = 1 means "image target j" (one qubit per target).

  maximise   sum_j r_j x_j
  subject to x_j * x_k = 0   for every conflicting pair (j, k)

This is "weighted interval scheduling". It is classically easy: a dynamic
program solves it exactly in O(n log n). We use it because it is small enough
for real hardware while still having genuine constraints, not because QAOA
could beat a classical solver on it.

Why targets are sorted by start time
------------------------------------
Qubit j is the j-th target in time order. Conflicts then mostly join qubits
with nearby indices (j, j+1, j+2), which helps later when the circuit is mapped
onto a chip where only neighbouring qubits interact directly.
"""
import itertools

import numpy as np

# Generator settings. Chosen so a 6-target instance has a non-trivial mix of
# conflicts (roughly 5-13 of the 15 possible pairs over seeds 42, 0, 7, 99, 123).
HORIZON_PER_TARGET = 10   # length of the pass grows with n, keeping density similar
MIN_DURATION = 8          # shortest imaging window
MAX_DURATION = 20         # longest imaging window
SLEW_TIME = 4             # minimum gap needed to turn between two targets
PENALTY_D = 20            # conflict penalty, strictly > max reward (10)


def windows_conflict(start_j, end_j, start_k, end_k, slew: int = SLEW_TIME) -> bool:
    """
    True if targets j and k cannot both be imaged.

    Two windows are compatible only if one ends at least `slew` time units
    before the other starts. Otherwise (overlap, or a gap shorter than the
    slew time) they conflict.
    """
    return start_k < end_j + slew and start_j < end_k + slew


def make_time_window_instance(n_targets: int = 6, seed: int = 42) -> dict:
    """
    Generate a reproducible single-satellite time-window instance.

    Returns
    -------
    dict with keys:
      rewards    -- (n,) int array, values in [1, 10]
      windows    -- (n, 2) int array of [start, end], sorted by start time
      conflicts  -- list of (j, k) pairs with j < k that cannot both be imaged
      n_targets  -- n (also the number of qubits)
      slew       -- slew time used to decide conflicts
      D          -- penalty weight for a violated conflict (> max reward)

    The instance is not filtered or adjusted after drawing: whatever the
    seed produces is what we report (including ties for the optimum).
    """
    rng = np.random.default_rng(seed)
    horizon = HORIZON_PER_TARGET * n_targets

    rewards = rng.integers(1, 11, size=n_targets)                  # [1, 10]
    durations = rng.integers(MIN_DURATION, MAX_DURATION + 1, size=n_targets)
    starts = rng.integers(0, horizon - durations + 1)              # window fits in the pass

    # Sort targets chronologically so qubit index = time order
    order = np.argsort(starts, kind="stable")
    starts, durations, rewards = starts[order], durations[order], rewards[order]
    ends = starts + durations

    conflicts = [
        (j, k)
        for j, k in itertools.combinations(range(n_targets), 2)
        if windows_conflict(starts[j], ends[j], starts[k], ends[k])
    ]

    return {
        "rewards": rewards,
        "windows": np.stack([starts, ends], axis=1),
        "conflicts": conflicts,
        "n_targets": n_targets,
        "slew": SLEW_TIME,
        "D": PENALTY_D,
    }


def is_feasible_tw(x: np.ndarray, inst: dict) -> bool:
    """True if bitstring x (x[j] = 1 means image target j) has no conflicting pair."""
    return all(not (x[j] and x[k]) for j, k in inst["conflicts"])
