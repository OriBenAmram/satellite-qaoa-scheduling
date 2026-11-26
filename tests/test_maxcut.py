import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from maxcut import square_graph, brute_force_maxcut


def test_brute_force_max_cut_value():
    G = square_graph()
    best_value, best_bitstrings = brute_force_maxcut(G)
    assert best_value == 4


def test_brute_force_optimal_bitstrings():
    # The two optimal partitions for a 4-cycle are the alternating ones
    G = square_graph()
    _, best_bitstrings = brute_force_maxcut(G)
    assert (0, 1, 0, 1) in best_bitstrings
    assert (1, 0, 1, 0) in best_bitstrings
