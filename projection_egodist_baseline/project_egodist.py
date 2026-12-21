# Compute EgoDist signatures on the pairwise projection of a hypergraph.

from __future__ import annotations

from itertools import combinations
from typing import Sequence

import networkx as nx
import numpy as np


def _coerce_edge(edge) -> tuple:

    if isinstance(edge, dict):
        for key in ("members", "nodes", "edge"):
            if key in edge:
                return tuple(edge[key])
    if isinstance(edge, (str, bytes)):
        raise TypeError("A hyperedge was a string rather than a node collection")
    try:
        return tuple(edge)
    except TypeError as exc:
        raise TypeError(f"Cannot interpret hyperedge {edge!r}") from exc


def hyperedges_from_object(H) -> list[tuple]:

    edges_obj = getattr(H, "edges", None)

    if edges_obj is not None:
        members_fn = getattr(edges_obj, "members", None)
        if callable(members_fn):
            try:
                members = members_fn(dtype=dict)
                if isinstance(members, dict):
                    return [_coerce_edge(v) for v in members.values()]
            except TypeError:
                pass
            except Exception:

                pass

            try:
                members = members_fn()
                if isinstance(members, dict):
                    return [_coerce_edge(v) for v in members.values()]
                vals = list(members)
                if vals and not isinstance(vals[0], (str, bytes, int, np.integer)):
                    return [_coerce_edge(v) for v in vals]
            except Exception:
                pass

        if isinstance(edges_obj, dict):
            return [_coerce_edge(v) for v in edges_obj.values()]

        try:
            vals = list(edges_obj)
            if vals:
                first = vals[0]
                if not isinstance(first, (str, bytes, int, np.integer)):
                    return [_coerce_edge(v) for v in vals]
        except Exception:
            pass

    for attr in ("hyperedges", "edge_list", "edgelist", "memberships"):
        obj = getattr(H, attr, None)
        if obj is None:
            continue
        try:
            obj = obj() if callable(obj) else obj
            if isinstance(obj, dict):
                return [_coerce_edge(v) for v in obj.values()]
            vals = list(obj)
            return [_coerce_edge(v) for v in vals]
        except Exception:
            continue

    raise TypeError(
        "Could not extract hyperedge memberships from object of type "
        f"{type(H).__name__}. Inspect its edge API and extend "
        "hyperedges_from_object() if needed."
    )


def nodes_from_object(H, edges: Sequence[Sequence] | None = None) -> list:

    nodes: set = set()

    nodes_obj = getattr(H, "nodes", None)
    if nodes_obj is not None:
        try:
            nodes.update(list(nodes_obj))
        except Exception:
            pass

    for attr in ("n", "N"):
        val = getattr(H, attr, None)
        if isinstance(val, (int, np.integer)) and int(val) >= 0:
            nodes.update(range(int(val)))

    meta = getattr(H, "meta", None)
    if isinstance(meta, dict):
        for key in ("n", "N", "n_nodes"):
            val = meta.get(key)
            if isinstance(val, (int, np.integer)) and int(val) >= 0:
                nodes.update(range(int(val)))

    if edges is None:
        edges = hyperedges_from_object(H)
    for e in edges:
        nodes.update(e)

    return list(nodes)


def clique_projection(H) -> nx.Graph:

    hedges = hyperedges_from_object(H)
    nodes = nodes_from_object(H, hedges)

    G = nx.Graph()
    G.add_nodes_from(nodes)
    for hedge in hedges:

        unique = list(dict.fromkeys(hedge))
        if len(unique) >= 2:
            G.add_edges_from(combinations(unique, 2))
    return G


def graph_egodist_features(G: nx.Graph) -> np.ndarray:

    nodes = list(G.nodes())
    n = len(nodes)
    if n == 0:
        return np.empty((0, 3), dtype=float)

    deg = dict(G.degree())
    dvals = np.asarray([deg[u] for u in nodes], dtype=float)
    dmin = float(dvals.min())
    dmax = float(dvals.max())
    if dmax > dmin:
        dnorm = (dvals - dmin) / (dmax - dmin)
    else:
        dnorm = np.zeros_like(dvals)

    tri = nx.triangles(G)

    cvals = np.zeros(n, dtype=float)
    pvals = np.zeros(n, dtype=float)

    for k, u in enumerate(nodes):
        du = int(deg[u])
        tu = int(tri[u])

        if du >= 2:
            cvals[k] = 2.0 * tu / (du * (du - 1))

        if du > 0:
            denom = du + sum(deg[v] for v in G.neighbors(u))

            numer = 2.0 * (du + tu)
            if denom > 0:
                pvals[k] = numer / denom

    X = np.column_stack((dnorm, np.clip(cvals, 0.0, 1.0), np.clip(pvals, 0.0, 1.0)))

    return X


def projected_feature_table(H) -> np.ndarray:
    G = clique_projection(H)
    return graph_egodist_features(G)
