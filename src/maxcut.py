import itertools
import networkx as nx


def square_graph() -> nx.Graph:
    """4-node cycle: 0-1-2-3-0. Max cut = 4 (alternating partition)."""
    G = nx.Graph()
    G.add_edges_from([(0, 1), (1, 2), (2, 3), (3, 0)])
    return G


def cut_size(G: nx.Graph, bitstring: tuple) -> int:
    """Count edges crossing the partition defined by bitstring (0=left, 1=right)."""
    return sum(1 for u, v in G.edges() if bitstring[u] != bitstring[v])


def brute_force_maxcut(G: nx.Graph) -> tuple[int, list[tuple]]:
    """Try all 2^n partitions; return (max_cut_value, list_of_optimal_bitstrings)."""
    n = G.number_of_nodes()
    best_value = -1
    best_bitstrings = []
    for bits in itertools.product([0, 1], repeat=n):
        value = cut_size(G, bits)
        if value > best_value:
            best_value = value
            best_bitstrings = [bits]
        elif value == best_value:
            best_bitstrings.append(bits)
    return best_value, best_bitstrings
