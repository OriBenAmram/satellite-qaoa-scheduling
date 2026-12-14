import numpy as np
import pytest

from stats import wilson_interval


def test_matches_published_value():
    # Textbook example: 10 successes in 100 trials, 95% Wilson interval = [0.0552, 0.1744]
    lo, hi = wilson_interval(10, 100, confidence=0.95)
    assert lo == pytest.approx(0.0552, abs=1e-4)
    assert hi == pytest.approx(0.1744, abs=1e-4)


@pytest.mark.parametrize("k", [0, 1, 7, 62, 2000, 3999, 4000])
def test_contains_estimate_and_stays_in_0_1(k):
    n = 4000
    lo, hi = wilson_interval(k, n)
    assert 0.0 <= lo <= k / n <= hi <= 1.0


def test_zero_hits_still_has_width():
    # Seeing the optimum 0 times in 4000 shots does NOT prove P(opt) = 0.
    lo, hi = wilson_interval(0, 4000)
    assert lo == 0.0
    assert 0.0 < hi < 0.002


def test_more_shots_narrower_interval():
    # Same estimate (5%), 10x more shots -> narrower interval
    lo1, hi1 = wilson_interval(20, 400)
    lo2, hi2 = wilson_interval(200, 4000)
    assert (hi2 - lo2) < (hi1 - lo1)


def test_higher_confidence_wider_interval():
    lo95, hi95 = wilson_interval(62, 4000, confidence=0.95)
    lo99, hi99 = wilson_interval(62, 4000, confidence=0.99)
    assert lo99 < lo95 and hi99 > hi95


def test_coverage_is_about_99_percent():
    # The meaning of "99% interval": if we repeat the experiment many times,
    # about 99% of the intervals contain the true probability.
    # Simulate 2000 experiments of 4000 shots with true P = 1/64 (random guessing).
    rng = np.random.default_rng(0)
    p_true, n = 1 / 64, 4000
    hits = rng.binomial(n, p_true, size=2000)
    covered = [lo <= p_true <= hi for lo, hi in (wilson_interval(int(k), n) for k in hits)]
    assert 0.98 <= np.mean(covered) <= 1.0


@pytest.mark.parametrize("k, n", [(1, 0), (-1, 10), (11, 10)])
def test_rejects_invalid_input(k, n):
    with pytest.raises(ValueError):
        wilson_interval(k, n)
