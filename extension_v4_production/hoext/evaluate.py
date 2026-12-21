# Evaluate family recovery from pairwise distances.

from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.metrics import adjusted_rand_score, average_precision_score

DEFAULT_LINKAGE = "average"


def pair_arrays(D: np.ndarray, labels: Sequence) -> tuple:
    n = len(labels)
    iu = np.triu_indices(n, k=1)
    lab = np.asarray(labels)
    same = (lab[iu[0]] == lab[iu[1]]).astype(int)
    dist = np.asarray(D)[iu]
    return dist, same


def aupr_from_distances(D: np.ndarray, labels: Sequence) -> Dict[str, float]:
    dist, same = pair_arrays(D, labels)
    if same.sum() == 0 or same.sum() == same.size:
        return {"AUPR": float("nan")}
    return {"AUPR": float(average_precision_score(same, -dist))}


def cluster_from_distances(
    D: np.ndarray, k: int, method: str = DEFAULT_LINKAGE
) -> np.ndarray:
    Dc = np.asarray(D, dtype=float).copy()
    np.fill_diagonal(Dc, 0.0)
    Dc = 0.5 * (Dc + Dc.T)
    Z = linkage(squareform(Dc, checks=False), method=method)
    return fcluster(Z, t=k, criterion="maxclust")


def evaluate(
    D: np.ndarray,
    labels: Sequence,
    linkage_method: str = DEFAULT_LINKAGE,
) -> Dict[str, float]:

    lab = np.asarray(labels)
    k = len(np.unique(lab))
    res = aupr_from_distances(D, lab)

    rec = cluster_from_distances(D, k, linkage_method)
    res["ARI"] = float(adjusted_rand_score(lab, rec))

    res["n_objects"] = int(len(lab))
    res["n_groups"] = int(k)
    return res


def pairwise_matrix(method, hgs: List, progress: bool = False) -> np.ndarray:

    n = len(hgs)
    D = np.zeros((n, n), dtype=float)
    signatures = [method.signature(h) for h in hgs]
    for i in range(n):
        for j in range(i + 1, n):
            D[i, j] = D[j, i] = float(method.distance(signatures[i], signatures[j]))
    if not np.isfinite(D).all():
        bad = int((~np.isfinite(D)).sum())
        raise FloatingPointError(f"{method.name}: {bad} non-finite distances")
    return D
