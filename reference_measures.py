# Compute the Hyper NetSimile and Hyperedge Portrait Divergence signatures for the group-switch experiment.

from collections import Counter
import itertools

import numpy as np
from scipy import sparse
from scipy.spatial.distance import jensenshannon


def row_data(n, edges):
    sizes = np.fromiter(map(len, edges), int)
    nodes = np.fromiter(itertools.chain.from_iterable(edges), int)
    edge_ids = np.repeat(np.arange(len(edges)), sizes)
    H = sparse.csr_matrix((np.ones(len(nodes), bool), (nodes, edge_ids)), shape=(n, len(edges)))
    pair_counts = (H.astype(np.int64) @ H.astype(np.int64).T).toarray()
    binary = pair_counts > 0
    np.fill_diagonal(binary, False)
    return sizes, H, binary


def hns(sizes, H, binary):
    degree = np.diff(H.indptr)
    neighbors = binary.sum(axis=1)
    avg_neighbors = (binary @ neighbors) / np.maximum(neighbors, 1)
    avg_hyperdegree = (binary @ degree) / np.maximum(neighbors, 1)
    two_steps = (binary @ binary) & ~binary
    np.fill_diagonal(two_steps, False)
    n_two = two_steps.sum(axis=1)
    means = np.asarray(H @ sizes).ravel() / np.maximum(degree, 1)
    var = np.asarray(H @ (sizes**2)).ravel() / np.maximum(degree, 1) - means**2
    fields = (neighbors, degree, means, np.sqrt(np.maximum(var, 0)),
              avg_neighbors, avg_hyperdegree, n_two)
    return np.array([(np.median(v), np.mean(v), np.std(v)) for v in fields]).ravel()


def hpd(sizes, H, block=128):
    edge_count = len(sizes)
    orders = np.arange(2, int(sizes.max()) + 1)
    incidence_t = H.T.tocsr()
    groups = [np.flatnonzero(sizes == k) for k in orders]
    portrait = Counter()
    layers = []
    for start in range(0, edge_count, block):
        sources = np.arange(start, min(start + block, edge_count))
        order_sources = sizes[sources]
        frontier = np.zeros((edge_count, len(sources)), bool)
        frontier[sources, np.arange(len(sources))] = True
        seen = frontier.copy()
        ell = 0
        while True:
            for n, g in zip(orders, groups):
                counts = frontier[g].sum(axis=0)
                for m in orders:
                    selected = counts[order_sources == m]
                    for k, value in enumerate(np.bincount(selected)):
                        if value:
                            portrait[int(m), int(n), ell, k] += int(value)
            frontier = (incidence_t @ (H @ frontier)) & ~seen
            if not frontier.any():
                break
            seen |= frontier
            ell += 1
        layers.append((ell, Counter(order_sources)))
    diameter = max(ell for ell, _ in layers)
    for ell, source_counts in layers:
        for j in range(ell + 1, diameter + 1):
            for m, count in source_counts.items():
                for n in orders:
                    portrait[int(m), int(n), j, 0] += count
    assert sum(portrait.values()) == edge_count * len(orders) * (diameter + 1)
    return portrait


def portrait_distance(x, y):
    keys = sorted(x.keys() | y.keys())
    return float(jensenshannon([x.get(k, 0) for k in keys], [y.get(k, 0) for k in keys], base=2)**2)
