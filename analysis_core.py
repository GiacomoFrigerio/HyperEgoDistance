# Build weighted clique expansions, node features and discretized CDF distances.

import math

import numpy as np
from scipy import sparse
from scipy.spatial.distance import pdist, squareform


PROJECTIONS = ("size_loop", "size_noloop", "count_loop", "count_noloop")


def projection(record, rule):
    if rule not in PROJECTIONS:
        raise ValueError(rule)
    edges, n = record["edges"], int(record["n"])
    denominator = math.lcm(*(len(e) for e in edges)) if edges and rule.startswith("size_") else 1
    if denominator > 10**9:
        raise ValueError("Cardinality LCM exceeds the supported integer scale")
    rows, cols, values = [], [], []
    for edge in edges:
        if not edge or len(edge) != len(set(edge)) or any(int(u) != u or u < 0 or u >= n for u in edge):
            raise ValueError("Invalid hyperedge")
        unit = denominator // len(edge) if rule.startswith("size_") else 1
        for u in edge:
            for v in edge:
                if u != v or rule.endswith("_loop"):
                    rows.append(u)
                    cols.append(v)
                    values.append(unit)
    matrix = sparse.coo_matrix((np.asarray(values, dtype=np.int64), (rows, cols)), shape=(n, n)).tocsr()
    matrix.sum_duplicates()
    matrix.eliminate_zeros()
    matrix.sort_indices()
    return matrix, denominator


def weighted_features(matrix, denominator=1):
    strengths = np.asarray(matrix.sum(axis=1)).ravel()
    scaled = strengths / strengths.max() if strengths.max(initial=0) else np.zeros(matrix.shape[0])
    off = matrix.astype(float) / denominator
    off.setdiag(0)
    off.eliminate_zeros()
    adjacency = off.copy()
    adjacency.data[:] = 1
    degree = np.diff(adjacency.indptr)
    tri = off.copy()
    if tri.nnz:
        tri.data = np.cbrt(tri.data / tri.data.max())
    triangles = np.asarray((tri @ tri).multiply(tri).sum(axis=1)).ravel()
    clustering = np.divide(triangles, degree * (degree - 1), out=np.zeros_like(triangles), where=degree > 1)
    closed = adjacency.astype(np.int64)
    closed.setdiag(1)
    volume = closed @ strengths
    internal = np.asarray((closed @ matrix).multiply(closed).sum(axis=1)).ravel()
    persistence = np.divide(internal, volume, out=np.zeros_like(scaled), where=volume > 0)
    result = np.column_stack([scaled, clustering, persistence])
    if not np.isfinite(result).all() or np.any(result < -1e-12) or np.any(result > 1 + 1e-12):
        raise ValueError("Invalid weighted node features")
    return np.clip(result, 0, 1), strengths / denominator


def stabilize(values, bins):
    values = np.asarray(values, dtype=float).copy()
    grid = np.linspace(0, 1, bins + 1)
    nearest = grid[np.clip(np.rint(values * bins).astype(int), 0, bins)]
    mask = np.abs(values - nearest) <= 64 * np.finfo(float).eps
    values[mask] = nearest[mask]
    return values


def cdf_counts(values, bins, stable=True):
    values = np.asarray(values, dtype=float)
    if values.ndim != 2 or values.shape[1] not in (1, 2, 3) or not len(values):
        raise ValueError("Expected a nonempty node table with 1 to 3 coordinates")
    if not np.isfinite(values).all() or np.any(values < 0) or np.any(values > 1):
        raise ValueError("Coordinates must lie in [0,1]")
    values = stabilize(values, bins) if stable else values
    histogram, _ = np.histogramdd(values, bins=[bins] * values.shape[1], range=[(0, 1)] * values.shape[1])
    histogram = histogram.astype(np.int64)
    if histogram.sum() != len(values):
        raise AssertionError("Histogram dropped nodes")
    counts = histogram
    for axis in range(values.shape[1]):
        counts = counts.cumsum(axis=axis)
    return counts.ravel(), histogram


def cdf_matrix(counts, sizes):
    counts = np.asarray(counts, dtype=np.int64)
    sizes = np.asarray(sizes, dtype=np.int64)
    k = counts.shape[1]
    if k <= 1:
        raise ValueError("CDF signature has insufficient length")
    if np.all(sizes == sizes[0]):
        if k * int(sizes[0])**2 * 4 > np.iinfo(np.int64).max:
            raise OverflowError("Integer CDF distance would overflow")
        gram = counts @ counts.T
        diagonal = np.diag(gram)
        squared = diagonal[:, None] + diagonal[None, :] - 2 * gram
        if np.any(squared < 0):
            raise AssertionError("Negative exact squared distance")
        result = np.sqrt(squared.astype(float)) / float(sizes[0]) / np.sqrt(k - 1)
        exact = True
    else:
        result = squareform(pdist(counts / sizes[:, None])) / np.sqrt(k - 1)
        exact = False
    validate_matrix(result)
    return result, exact


def validate_matrix(matrix):
    matrix = np.asarray(matrix)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or not np.isfinite(matrix).all():
        raise ValueError("Invalid distance matrix shape or entries")
    if np.any(matrix < 0) or not np.array_equal(matrix, matrix.T) or np.any(np.diag(matrix) != 0):
        raise ValueError("Distance matrix is negative, asymmetric or has a nonzero diagonal")
