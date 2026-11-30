import numpy as np
import pytest
from satellite_instance import make_instance


def test_rewards_shape_and_range():
    inst = make_instance(seed=42)
    r = inst["rewards"]
    assert r.shape == (3, 4)
    assert r.dtype.kind == "i"  # integer dtype
    assert r.min() >= 1
    assert r.max() <= 10


def test_visibility_shape_and_dtype():
    inst = make_instance(seed=42)
    v = inst["visibility"]
    assert v.shape == (3, 4)
    assert v.dtype == bool


def test_conflicts_valid_pairs():
    inst = make_instance(seed=42)
    valid = {(0, 1), (0, 2), (1, 2)}
    for pair in inst["conflicts"]:
        assert tuple(pair) in valid


def test_penalty_weights_exceed_max_reward():
    inst = make_instance(seed=42)
    max_reward = int(inst["rewards"].max())
    assert inst["A"] > max_reward
    assert inst["C"] > max_reward
    assert inst["D"] > max_reward


def test_reproducibility():
    inst_a = make_instance(seed=7)
    inst_b = make_instance(seed=7)
    np.testing.assert_array_equal(inst_a["rewards"], inst_b["rewards"])
    np.testing.assert_array_equal(inst_a["visibility"], inst_b["visibility"])
    assert inst_a["conflicts"] == inst_b["conflicts"]


def test_different_seeds_differ():
    inst_a = make_instance(seed=0)
    inst_b = make_instance(seed=1)
    # With high probability rewards differ (1 in 10^12 chance of equality)
    assert not np.array_equal(inst_a["rewards"], inst_b["rewards"])
