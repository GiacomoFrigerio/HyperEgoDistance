# Compute HyperEgo node features, CDF signatures, and distances.
# The definitions come from the implementation used for the cluster benchmarks.

from __future__ import annotations
import math
from typing import Dict, Iterable, List, Optional
import numpy as np
import pandas as pd
import xgi


def canonical_edge(edge: Iterable[int]) -> frozenset:
    return frozenset(sorted(edge))


def get_edge_dict(H: xgi.Hypergraph) -> Dict[int, frozenset]:
    members = H.edges.members(dtype=dict)
    return {
        eid: canonical_edge(nodes) for eid, nodes in members.items() if len(nodes) >= 2
    }


def get_node_list(H: xgi.Hypergraph) -> List[int]:
    return sorted(list(H.nodes))


def get_incident_edges(H: xgi.Hypergraph) -> Dict[int, set]:
    edge_dict = get_edge_dict(H)
    inc = {u: set() for u in H.nodes}
    for eid, edge in edge_dict.items():
        for u in edge:
            inc[u].add(eid)
    return inc


def get_neighbors(H: xgi.Hypergraph) -> Dict[int, set]:
    edge_dict = get_edge_dict(H)
    neigh = {u: set() for u in H.nodes}
    for edge in edge_dict.values():
        s = set(edge)
        for u in s:
            neigh[u].update(s - {u})
    return neigh


def zhou_local_clustering_coefficients(H: xgi.Hypergraph) -> Dict[int, float]:

    edge_dict = get_edge_dict(H)
    incident = get_incident_edges(H)
    neighbors = get_neighbors(H)
    result: Dict[int, float] = {}

    for u in H.nodes:
        edge_ids = list(incident.get(u, set()))
        d_u = len(edge_ids)
        if d_u <= 1:
            result[u] = 0.0
            continue

        total_extra_overlap = 0.0
        for i in range(d_u):
            e1 = edge_dict[edge_ids[i]]
            for j in range(i + 1, d_u):
                e2 = edge_dict[edge_ids[j]]
                D1 = set(e1 - e2)
                D2 = set(e2 - e1)
                symmetric_difference = D1 | D2

                if not symmetric_difference:
                    extra_overlap = 0.0
                else:
                    neigh_D1 = (
                        set().union(*(neighbors.get(v, set()) for v in D1))
                        if D1
                        else set()
                    )
                    neigh_D2 = (
                        set().union(*(neighbors.get(v, set()) for v in D2))
                        if D2
                        else set()
                    )
                    extra_overlap = (len(neigh_D1 & D2) + len(neigh_D2 & D1)) / len(
                        symmetric_difference
                    )

                total_extra_overlap += extra_overlap

        result[u] = float(
            np.clip(2.0 * total_extra_overlap / (d_u * (d_u - 1)), 0.0, 1.0)
        )

    return result


def node_clustering_zhou(
    H: xgi.Hypergraph,
    u: int,
    coefficients: Optional[Dict[int, float]] = None,
) -> float:

    coeffs = (
        zhou_local_clustering_coefficients(H) if coefficients is None else coefficients
    )
    return float(coeffs.get(u, 0.0))


def node_degree_dict(H: xgi.Hypergraph) -> Dict[int, float]:
    d = {u: 0.0 for u in H.nodes}
    for edge in get_edge_dict(H).values():
        for u in edge:
            d[u] += 1.0
    return d


def egonet_node_set(
    H: xgi.Hypergraph, u: int, neighbors: Optional[Dict[int, set]] = None
) -> set:
    neigh = get_neighbors(H) if neighbors is None else neighbors
    return {u} | set(neigh.get(u, set()))


def egonet_persistence_closed_form(
    H: xgi.Hypergraph,
    u: int,
    neighbors: Optional[Dict[int, set]] = None,
    degrees: Optional[Dict[int, float]] = None,
    incident: Optional[Dict[int, set]] = None,
    edge_dict: Optional[Dict] = None,
) -> float:
    S = egonet_node_set(H, u, neighbors=neighbors)
    edge_dict = get_edge_dict(H) if edge_dict is None else edge_dict
    d = node_degree_dict(H) if degrees is None else degrees
    vol_S = sum(d.get(v, 0.0) for v in S)
    if vol_S <= 0:
        return 0.0

    inc = get_incident_edges(H) if incident is None else incident
    candidate_ids = set()
    for v in S:
        candidate_ids |= inc.get(v, set())
    num = 0.0
    for eid in candidate_ids:
        edge = edge_dict.get(eid)
        if edge is None:
            continue
        inter = len(edge & S)
        if inter > 0:
            num += (inter**2) / len(edge)
    return float(np.clip(num / vol_S, 0.0, 1.0))


def node_feature_table(H: xgi.Hypergraph) -> pd.DataFrame:
    nodes = get_node_list(H)
    edge_dict = get_edge_dict(H)
    inc = get_incident_edges(H)
    neigh = get_neighbors(H)
    degrees = node_degree_dict(H)
    zhou_c = zhou_local_clustering_coefficients(H)

    raw_h = np.array([len(inc.get(u, set())) for u in nodes], dtype=float)
    max_h = raw_h.max() if len(raw_h) else 0.0
    h = np.zeros_like(raw_h) if max_h <= 0 else raw_h / max_h
    c = np.array([zhou_c.get(u, 0.0) for u in nodes], dtype=float)
    p = np.array(
        [
            egonet_persistence_closed_form(
                H,
                u,
                neighbors=neigh,
                degrees=degrees,
                incident=inc,
                edge_dict=edge_dict,
            )
            for u in nodes
        ],
        dtype=float,
    )
    return pd.DataFrame({"node": nodes, "h": h, "c": c, "p": p})


def cdf_1d(values: np.ndarray, bins: int = 20, value_range=(0.0, 1.0)) -> np.ndarray:
    hist, _ = np.histogram(values, bins=bins, range=value_range, density=False)
    hist = hist.astype(float)
    if hist.sum() == 0:
        return np.zeros_like(hist)
    return np.cumsum(hist / hist.sum())


def cdf_2d(x: np.ndarray, y: np.ndarray, bins: int = 15) -> np.ndarray:
    hist, _ = np.histogramdd(
        np.column_stack([x, y]),
        bins=(bins, bins),
        range=((0.0, 1.0), (0.0, 1.0)),
        density=False,
    )
    hist = hist.astype(float)
    if hist.sum() == 0:
        return np.zeros_like(hist)
    pdf = hist / hist.sum()
    return pdf.cumsum(axis=0).cumsum(axis=1)


def cdf_3d(x: np.ndarray, y: np.ndarray, z: np.ndarray, bins: int = 10) -> np.ndarray:
    hist, _ = np.histogramdd(
        np.column_stack([x, y, z]),
        bins=(bins, bins, bins),
        range=((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)),
        density=False,
    )
    hist = hist.astype(float)
    if hist.sum() == 0:
        return np.zeros_like(hist)
    pdf = hist / hist.sum()
    return pdf.cumsum(axis=0).cumsum(axis=1).cumsum(axis=2)


def hyper_ego_signature(
    H: xgi.Hypergraph,
    mode: str = "hcp",
    bins_1d: int = 20,
    bins_2d: int = 15,
    bins_3d: int = 10,
) -> np.ndarray:
    df = node_feature_table(H)
    h, c, p = df["h"].to_numpy(), df["c"].to_numpy(), df["p"].to_numpy()
    if mode == "h":
        return cdf_1d(h, bins=bins_1d)
    if mode == "c":
        return cdf_1d(c, bins=bins_1d)
    if mode == "p":
        return cdf_1d(p, bins=bins_1d)
    if mode == "hc":
        return cdf_2d(h, c, bins=bins_2d)
    if mode == "hp":
        return cdf_2d(h, p, bins=bins_2d)
    if mode == "cp":
        return cdf_2d(c, p, bins=bins_2d)
    if mode == "hcp":
        return cdf_3d(h, c, p, bins=bins_3d)
    raise ValueError("mode must be one of: h, c, p, hc, hp, cp, hcp")


def normalize_signature_distance(
    raw: float, signature_size: int, metric: str = "l2"
) -> float:
    m = max(int(signature_size), 1)
    denom = math.sqrt(m) if metric == "l2" else float(m)
    return float(np.clip(raw / denom, 0.0, 1.0))


def signature_distance(
    x1: np.ndarray, x2: np.ndarray, metric: str = "l2", normalize: bool = True
) -> float:
    a, b = np.asarray(x1, dtype=float).ravel(), np.asarray(x2, dtype=float).ravel()
    if metric == "l2":
        d = float(np.linalg.norm(a - b))
    elif metric == "l1":
        d = float(np.abs(a - b).sum())
    else:
        raise ValueError("metric must be 'l1' or 'l2'")
    return normalize_signature_distance(d, a.size, metric=metric) if normalize else d
