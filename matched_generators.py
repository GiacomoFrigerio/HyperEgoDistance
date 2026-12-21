# Build ER, degree-heterogeneous, and rewired-ring hypergraphs with exact edge counts.
# These are the matched-resource generators used by the synthetic benchmark.

from __future__ import annotations
import math
from typing import Dict, Iterable, List, Sequence
import numpy as np
import xgi


def check_possible_edges(N: int, s: int, m: int) -> None:
    total = math.comb(N, s)
    if m > total:
        raise ValueError(
            f"Cannot sample {m} unique edges of size {s} from N={N}; only C(N,s)={total} possible."
        )


def canonical_edge(nodes: Iterable[int]) -> frozenset:
    return frozenset(sorted(int(x) for x in nodes))


def make_hypergraph(N: int, edges: Iterable[Iterable[int]]) -> xgi.Hypergraph:
    H = xgi.Hypergraph()
    H.add_nodes_from(range(N))
    clean_edges = []
    seen = set()
    for edge in edges:
        e = canonical_edge(edge)
        if len(e) >= 2 and e not in seen:
            clean_edges.append(tuple(sorted(e)))
            seen.add(e)
    if clean_edges:
        H.add_edges_from(clean_edges)
    H.add_nodes_from(range(N))
    return H


def sample_unique_edges_exact(
    N: int,
    s: int,
    m: int,
    rng: np.random.Generator,
    weights: np.ndarray | None = None,
    existing: set[frozenset] | None = None,
    max_attempt_factor: int = 300,
) -> set[frozenset]:

    check_possible_edges(N, s, m)
    edges: set[frozenset] = set() if existing is None else set(existing)
    target_total = len(edges) + m
    attempts = 0
    max_attempts = max(20_000, max_attempt_factor * max(m, 1))

    if weights is not None:
        w = np.asarray(weights, dtype=float)
        w = np.maximum(w, 0.0)
        if w.sum() <= 0:
            w = None
        else:
            w = w / w.sum()
    else:
        w = None

    while len(edges) < target_total and attempts < max_attempts:
        attempts += 1
        nodes = rng.choice(N, size=s, replace=False, p=w)
        edges.add(canonical_edge(nodes))

    while len(edges) < target_total:
        nodes = rng.choice(N, size=s, replace=False, p=w)
        edges.add(canonical_edge(nodes))

    if existing is not None:
        new_edges = [e for e in edges if e not in existing]
        return set(new_edges[:m])
    return edges


def generate_er_exact(N: int, m_by_size: Dict[int, int], seed: int) -> xgi.Hypergraph:
    rng = np.random.default_rng(seed)
    edges: List[frozenset] = []
    for s, m in sorted(m_by_size.items()):
        edges.extend(sample_unique_edges_exact(N, s, int(m), rng))
    return make_hypergraph(N, edges)


def powerlaw_fitness(
    N: int, rng: np.random.Generator, gamma: float = 2.5, cutoff: int | None = None
) -> np.ndarray:

    if cutoff is None:
        cutoff = max(10, int(np.sqrt(N)))
    raw = rng.zipf(a=gamma, size=N).astype(float)
    raw = np.minimum(raw, float(cutoff))
    raw = np.maximum(raw, 1.0)
    return raw / raw.sum()


def generate_cm_exact_layer_edges(
    N: int,
    s: int,
    m: int,
    rng: np.random.Generator,
    weights: np.ndarray,
) -> set[frozenset]:

    total_stubs = int(s * m)
    p = np.asarray(weights, dtype=float)
    p = p / p.sum()
    deg = rng.multinomial(total_stubs, p)
    stubs = np.repeat(np.arange(N), deg)
    rng.shuffle(stubs)

    edges: set[frozenset] = set()
    for start in range(0, len(stubs) - s + 1, s):
        e = canonical_edge(stubs[start : start + s])
        if len(e) == s:
            edges.add(e)
        if len(edges) >= m:
            break

    missing = m - len(edges)
    if missing > 0:
        fill = sample_unique_edges_exact(N, s, missing, rng, weights=p, existing=edges)
        edges.update(fill)
    return set(list(edges)[:m])


def generate_cm_exact(
    N: int, m_by_size: Dict[int, int], seed: int, gamma: float = 2.5
) -> xgi.Hypergraph:
    rng = np.random.default_rng(seed)
    weights = powerlaw_fitness(N, rng, gamma=gamma, cutoff=max(18, N // 20))
    edges: List[frozenset] = []
    for s, m in sorted(m_by_size.items()):
        edges.extend(generate_cm_exact_layer_edges(N, s, int(m), rng, weights))
    return make_hypergraph(N, edges)


def local_edge_candidates(N: int, s: int, m: int) -> List[frozenset]:

    candidates: List[frozenset] = []
    max_offset = max(2, int(math.ceil(m / max(N, 1))) + 3)
    for offset in range(1, max_offset + 1):
        for start in range(N):
            if s == 2:
                e = canonical_edge([start, (start + offset) % N])
            else:
                e = canonical_edge([(start + offset * a) % N for a in range(s)])
            if len(e) == s:
                candidates.append(e)
            if len(set(candidates)) >= m:

                unique = list(dict.fromkeys(candidates))
                if len(unique) >= m:
                    return unique[:m]
    unique = list(dict.fromkeys(candidates))
    return unique


def rewire_edge(
    edge: frozenset, N: int, p: float, rng: np.random.Generator
) -> frozenset:
    nodes = list(edge)
    if len(nodes) <= 1:
        return edge

    anchor = nodes[0]
    new_nodes = [anchor]
    used = {anchor}
    for u in nodes[1:]:
        if rng.random() < p:
            for _ in range(100):
                v = int(rng.integers(N))
                if v not in used:
                    new_nodes.append(v)
                    used.add(v)
                    break
            else:
                new_nodes.append(u)
                used.add(u)
        else:
            if u not in used:
                new_nodes.append(u)
                used.add(u)
            else:

                for _ in range(100):
                    v = int(rng.integers(N))
                    if v not in used:
                        new_nodes.append(v)
                        used.add(v)
                        break
    return canonical_edge(new_nodes)


def generate_ws_exact(
    N: int, m_by_size: Dict[int, int], rewiring_by_size: Sequence[float], seed: int
) -> xgi.Hypergraph:
    rng = np.random.default_rng(seed)
    all_edges: List[frozenset] = []
    for idx, (s, m) in enumerate(sorted(m_by_size.items())):
        p = (
            float(rewiring_by_size[idx])
            if idx < len(rewiring_by_size)
            else float(rewiring_by_size[-1])
        )
        base = local_edge_candidates(N, s, int(m))
        edges: set[frozenset] = set()

        for e in base:
            rw = rewire_edge(e, N=N, p=p, rng=rng)
            if len(rw) == s:
                edges.add(rw)
            if len(edges) >= m:
                break

        attempts = 0
        while len(edges) < m and attempts < max(20_000, 300 * m):
            attempts += 1
            start = int(rng.integers(N))
            offset = int(rng.integers(1, max(2, min(N, 12))))
            if s == 2:
                e = canonical_edge([start, (start + offset) % N])
            else:
                e = canonical_edge([(start + offset * a) % N for a in range(s)])
            if len(e) != s:
                continue
            rw = rewire_edge(e, N=N, p=p, rng=rng)
            if len(rw) == s:
                edges.add(rw)

        missing = m - len(edges)
        if missing > 0:
            fill = sample_unique_edges_exact(N, s, missing, rng, existing=edges)
            edges.update(fill)
        all_edges.extend(list(edges)[:m])
    return make_hypergraph(N, all_edges)
