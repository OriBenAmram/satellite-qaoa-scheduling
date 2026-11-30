import numpy as np


def make_instance(seed: int = 42) -> dict:
    """
    Generate a reproducible satellite scheduling instance.

    3 satellites, 4 ground targets. Each satellite must image exactly one
    target; no two satellites may image the same target. Visibility and
    conflicts add hard constraints encoded later in the QUBO.

    Returns
    -------
    dict with keys:
      rewards      -- (3, 4) int array, values in [1, 10]
      visibility   -- (3, 4) bool array; True means the satellite can see that target
      conflicts    -- list of (sat_i, sat_k) int pairs that cannot both be active
      n_satellites -- 3
      n_targets    -- 4
      A            -- penalty weight for assignment constraints (> max reward)
      C            -- penalty weight for invisible-pair constraint (> max reward)
      D            -- penalty weight for conflict constraint (> max reward)
    """
    rng = np.random.default_rng(seed)

    rewards = rng.integers(1, 11, size=(3, 4))  # uniform in [1, 10]

    # Each (satellite, target) pair independently visible with probability 0.75
    visibility = rng.random(size=(3, 4)) < 0.75

    # Each of the 3 possible satellite pairs conflicts with probability 0.3
    pairs = [(0, 1), (0, 2), (1, 2)]
    conflicts = [pair for pair in pairs if rng.random() < 0.3]

    return {
        "rewards": rewards,
        "visibility": visibility,
        "conflicts": conflicts,
        "n_satellites": 3,
        "n_targets": 4,
        "A": 20,  # strictly > max reward (10)
        "C": 20,
        "D": 20,
    }
