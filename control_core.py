# Compare group arrangements while holding their pair counts fixed.

import itertools

import numpy as np

from analysis_core import PROJECTIONS, projection, weighted_features


TRADE_A = ((0, 1, 2), (0, 3, 4), (1, 3, 5), (2, 4, 5))


TRADE_B = ((0, 1, 3), (0, 2, 4), (1, 2, 5), (3, 4, 5))


def hyper_clustering(record):
    n = record['n']
    edges = [frozenset(e) for e in record['edges'] if len(e) >= 2]
    if len(edges) != len(set(edges)):
        raise ValueError('The generated/saved simple hypergraph has duplicate edges')
    incident, neighbors = [[] for _ in range(n)], [set() for _ in range(n)]
    for e in edges:
        for u in e:
            incident[u].append(e)
            neighbors[u].update(e - {u})
    result = np.zeros(n)
    for u, local in enumerate(incident):
        d = len(local)
        if d <= 1:
            continue
        total = 0.0
        for a, b in itertools.combinations(local, 2):
            D1, D2 = a - b, b - a
            denominator = len(D1) + len(D2)
            if not denominator:
                continue
            N1 = set().union(*(neighbors[v] for v in D1)) if D1 else set()
            N2 = set().union(*(neighbors[v] for v in D2)) if D2 else set()
            total += (len(N1 & D2) + len(N2 & D1)) / denominator
        result[u] = np.clip(2 * total / (d * (d - 1)), 0, 1)
    return result


def graph_features(record):
    weighted, strengths, matrices = {}, {}, {}
    for rule in PROJECTIONS:
        matrix, denominator = projection(record, rule)
        weighted[rule], strengths[rule] = weighted_features(matrix, denominator)
        matrices[rule] = (matrix, denominator)
    hcp = weighted['size_loop'].copy()
    hcp[:, 1] = hyper_clustering(record)
    return hcp, weighted, strengths, matrices


def exact_projection_equal(matrices_a, matrices_b):
    errors = {}
    for rule in PROJECTIONS:
        a, da = matrices_a[rule]
        b, db = matrices_b[rule]
        diff = a * db - b * da
        error = int(np.max(np.abs(diff.data), initial=0))
        errors[rule] = error
        if error:
            raise AssertionError(f'Twin projection changed for {rule}: {error}')
    return errors
