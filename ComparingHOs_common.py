# Shared generators, comparison methods and benchmark scores.
# HyperEgo features and signatures are imported from hyperego.py.

from __future__ import annotations
from hyperego import (
    get_edge_dict,
    hyper_ego_signature,
    node_degree_dict,
    node_feature_table,
    signature_distance,
)

import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import xgi
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform, canberra
from sklearn.metrics import adjusted_rand_score, average_precision_score


def setup_agostinelli_imports(project_dir: Optional[Path] = None) -> Path:

    project_dir = (
        Path(__file__).resolve().parent if project_dir is None else Path(project_dir)
    )
    code_path = project_dir / "Hor_dissimilarity_measures" / "code"
    if not code_path.exists():
        raise FileNotFoundError(
            f"Cannot find {code_path}. Run from the folder containing "
            "Hor_dissimilarity_measures/code/."
        )
    code_path_str = str(code_path.resolve())
    if code_path_str not in sys.path:
        sys.path.insert(0, code_path_str)
    return code_path


setup_agostinelli_imports()

from hypergraph_distances import (
    feature_vec,
    hyper_portrait_divergence,
    hyperedge_portrait,
)
from hypergraph_models import (
    powerlaw_degree_distribution,
    stratified_cm_hypergraph,
    stratified_er_hypergraph,
    stratified_ws_hypergraph,
)


def now_string() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_json(obj: dict, path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=str)


def sanitize_filename(name: str) -> str:
    return (
        str(name)
        .replace(" ", "_")
        .replace("/", "_")
        .replace("\\", "_")
        .replace(":", "_")
        .replace("|", "_")
        .replace("=", "_")
    )


def add_all_nodes(H: xgi.Hypergraph, N: int) -> xgi.Hypergraph:
    H.add_nodes_from(range(N))
    return H


def _fix_degree_sequence_sum(deg_seq: Sequence[int], edge_size: int) -> List[int]:
    deg_seq = list(map(int, deg_seq))
    total = sum(deg_seq)
    rem = total % edge_size
    if rem == 0:
        return deg_seq
    needed = edge_size - rem

    idxs = np.random.default_rng(abs(hash(tuple(deg_seq))) % (2**32)).choice(
        len(deg_seq), size=needed, replace=False
    )
    for idx in idxs:
        deg_seq[int(idx)] += 1
    return deg_seq


def make_powerlaw_layer_degrees(
    N: int,
    gamma: float,
    mean_target: float,
    edge_size: int,
    seed: int,
    cutoff: Optional[int] = None,
) -> List[int]:
    if cutoff is None:
        cutoff = max(18, N // 20)
    seq = np.array(
        powerlaw_degree_distribution(N, gamma, seed=seed, cutoff=cutoff), dtype=float
    )
    seq = np.maximum(seq, 1.0)
    seq = seq * (mean_target / max(seq.mean(), 1e-12))
    seq = np.maximum(np.round(seq), 1).astype(int)
    return _fix_degree_sequence_sum(seq.tolist(), edge_size=edge_size)


def scaled_er_ps(N: int, mean_degrees=(4.0, 2.0, 1.0)) -> tuple:

    ps = []
    for idx, k_mean in enumerate(mean_degrees):
        edge_size = idx + 2
        denom = math.comb(N - 1, edge_size - 1)
        ps.append(float(k_mean / denom))
    return tuple(ps)


def generate_er_family(
    n_samples: int, N: int, ps: Sequence[float], p_type: str = "prob", seed: int = 0
) -> List[xgi.Hypergraph]:
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_samples):
        H = stratified_er_hypergraph(
            N=N, ps=list(ps), p_type=p_type, seed=int(rng.integers(1_000_000_000))
        )
        out.append(add_all_nodes(H, N))
    return out


def generate_ws_family(
    n_samples: int, N: int, ps: Sequence[float], seed: int = 0
) -> List[xgi.Hypergraph]:
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_samples):
        H = stratified_ws_hypergraph(
            N=N, ps=list(ps), seed=int(rng.integers(1_000_000_000))
        )
        out.append(add_all_nodes(H, N))
    return out


def generate_cm_family(
    n_samples: int,
    N: int,
    mean_degrees: Sequence[float],
    gamma: float = 2.5,
    cutoff: Optional[int] = None,
    seed: int = 0,
) -> List[xgi.Hypergraph]:
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_samples):
        order_deg_list = []
        for layer_idx, mean_target in enumerate(mean_degrees):
            edge_size = layer_idx + 2
            seq = make_powerlaw_layer_degrees(
                N=N,
                gamma=gamma,
                mean_target=float(mean_target),
                edge_size=edge_size,
                seed=int(rng.integers(1_000_000_000)),
                cutoff=cutoff,
            )
            order_deg_list.append(seq)
        H = stratified_cm_hypergraph(
            order_deg_list=order_deg_list, seed=int(rng.integers(1_000_000_000))
        )
        out.append(add_all_nodes(H, N))
    return out


def pairwise_from_items(
    items: Sequence, distance_fn, name: str, verbose: bool = True
) -> np.ndarray:
    n = len(items)
    D = np.zeros((n, n), dtype=float)
    for i in range(n):
        if verbose and (i == 0 or (i + 1) % 5 == 0 or i == n - 1):
            print(f"[{now_string()}] {name} row {i+1}/{n}", flush=True)
        for j in range(i + 1, n):
            d = distance_fn(items[i], items[j])
            D[i, j] = d
            D[j, i] = d
    return D


def hns_repo_distance(a, b):

    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)

    if a.shape != b.shape:
        raise ValueError(
            f"HNS signatures have different shapes: {a.shape} vs {b.shape}"
        )

    if a.size == 0:
        return 0.0

    return float(canberra(a, b) / a.size)


def distance_matrix_to_condensed(D: np.ndarray) -> np.ndarray:
    D = np.asarray(D, dtype=float)
    np.fill_diagonal(D, 0.0)
    if not np.allclose(D, D.T):
        raise ValueError("Distance matrix is not symmetric")
    return squareform(D, checks=True)


def cluster_from_distance_matrix(
    D: np.ndarray, n_clusters: int, linkage_method: str = "average"
) -> np.ndarray:
    Z = linkage(distance_matrix_to_condensed(D), method=linkage_method)
    return fcluster(Z, t=n_clusters, criterion="maxclust")


def pairwise_truth_and_scores(
    D: np.ndarray, labels: Sequence[str]
) -> Tuple[np.ndarray, np.ndarray]:
    labels = np.asarray(labels)
    iu = np.triu_indices_from(D, k=1)
    y_true = (labels[iu[0]] == labels[iu[1]]).astype(int)
    y_score = -D[iu]
    return y_true, y_score


def evaluate_distance_matrix(
    D: np.ndarray, labels: Sequence[str], linkage_method: str = "average"
) -> Dict[str, float]:
    labels = np.asarray(labels)
    label_map = {lab: i for i, lab in enumerate(np.unique(labels))}
    y_true = np.array([label_map[x] for x in labels])
    pred = cluster_from_distance_matrix(
        D, n_clusters=len(np.unique(labels)), linkage_method=linkage_method
    )
    truth, scores = pairwise_truth_and_scores(D, labels)
    return {
        "AUPR": float(average_precision_score(truth, scores)),
        "ARI": float(adjusted_rand_score(y_true, pred)),
    }


def evaluate_all(
    distance_matrices: Dict[str, np.ndarray],
    labels: Sequence[str],
    linkage_method: str = "average",
) -> pd.DataFrame:
    rows = []
    for method, D in distance_matrices.items():
        rows.append(
            {
                "method": method,
                **evaluate_distance_matrix(D, labels, linkage_method=linkage_method),
            }
        )
    return (
        pd.DataFrame(rows)
        .sort_values(["AUPR", "ARI"], ascending=False)
        .reset_index(drop=True)
    )


def save_distance_matrices(
    distance_matrices: Dict[str, np.ndarray], matrix_dir: str | Path
) -> None:
    matrix_dir = ensure_dir(matrix_dir)
    for method, D in distance_matrices.items():
        np.save(matrix_dir / f"{sanitize_filename(method)}.npy", D)


HYPEREGO_MODES = ["h", "c", "p", "hc", "hp", "cp", "hcp"]
HYPEREGO_METHODS = [f"HyperEgo-{m}" for m in HYPEREGO_MODES]
ALL_METHODS = ["HNS", "HPD"] + HYPEREGO_METHODS
