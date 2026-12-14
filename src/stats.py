"""
Statistics for shot-based results (roadmap item 3.6).

On the exact simulator we know P(opt) exactly. On a noisy simulator or real
hardware we only have SHOTS: we run the circuit N times and count how often
(k times) the optimal bitstring came out. k/N is an estimate of P(opt), and
it wobbles from run to run. A confidence interval says how far it could
plausibly be from the true value.
"""
import math

from scipy.stats import norm


def wilson_interval(k: int, n: int, confidence: float = 0.99) -> tuple[float, float]:
    """
    Wilson score confidence interval for a probability estimated from k
    successes in n shots.

    Why Wilson and not the textbook "p +- z*sqrt(p(1-p)/n)"?
    The textbook interval breaks down for small probabilities: with k = 0 it
    has width zero (claiming we know P = 0 exactly), and it can go below 0.
    Our probabilities are small (random guessing gives P(opt) = 1/64), so we
    use Wilson, which stays inside [0, 1] and behaves well near 0.

    Formula, with p = k/n and z the normal quantile for the confidence level
    (z = 2.576 for 99%):

        centre = (p + z^2/(2n)) / (1 + z^2/n)
        half   = z / (1 + z^2/n) * sqrt( p(1-p)/n + z^2/(4n^2) )

    Returns (lower, upper). Our pre-registered success test for the hardware
    run (docs/DECISIONS.md) is: lower bound of the 99% interval > random baseline.
    """
    if n <= 0:
        raise ValueError("n must be positive")
    if not 0 <= k <= n:
        raise ValueError("k must be between 0 and n")

    z = float(norm.ppf(1 - (1 - confidence) / 2))     # two-sided: 99% -> z = 2.576
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z / denom * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))
    # At k = 0 (or k = n) the exact bound is 0 (or 1); rounding can give 1e-19.
    lower = 0.0 if k == 0 else max(0.0, centre - half)
    upper = 1.0 if k == n else min(1.0, centre + half)
    return lower, upper
