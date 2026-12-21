# Generate the RHG, CL, HSBM, HWS, FLAG, and AFF benchmark families.

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
import zlib

from .hgraph import HG, canonical

DEFAULT_PROFILE: Dict[int, float] = {2: 0.50, 3: 0.30, 4: 0.15, 5: 0.05}


def draw_size_sequence(
    rng: np.random.Generator, m: int, profile: Dict[int, float] = None
) -> np.ndarray:

    profile = DEFAULT_PROFILE if profile is None else profile
    sizes_, props = zip(*sorted(profile.items()))
    counts = np.floor(np.array(props) * m).astype(int)
    deficit = m - counts.sum()
    if deficit > 0:
        order = np.argsort(-np.array(props))
        for i in range(deficit):
            counts[order[i % len(order)]] += 1
    seq = np.repeat(np.array(sizes_), counts)
    rng.shuffle(seq)
    return seq


def _sample_weighted_edges(rng, n, sizes, weights, max_tries_factor=50):

    w = np.asarray(weights, dtype=float)
    w = w / w.sum()
    seen = set()
    edges: List[Tuple[int, ...]] = []
    tries = 0
    max_tries = max_tries_factor * len(sizes)
    for s in sizes:
        while True:
            tries += 1
            e = tuple(sorted(rng.choice(n, size=int(s), replace=False, p=w)))
            if e not in seen:
                seen.add(e)
                edges.append(e)
                break
            if tries > max_tries:
                seen.add(e)
                edges.append(e)
                break
    return edges


def _powerlaw_weights(rng, n, gamma):

    ranks = np.arange(1, n + 1, dtype=float)
    w = ranks ** (-1.0 / (gamma - 1.0))
    rng.shuffle(w)
    return w


def gen_RHG(rng, n, sizes, sigma=0.0):

    w = np.ones(n) if sigma <= 0 else rng.lognormal(mean=0.0, sigma=sigma, size=n)
    return _sample_weighted_edges(rng, n, sizes, w)


def gen_CL(rng, n, sizes, gamma=2.5):

    return _sample_weighted_edges(rng, n, sizes, _powerlaw_weights(rng, n, gamma))


def gen_HSBM(rng, n, sizes, p_within=0.6, n_blocks=5):

    block = rng.integers(0, n_blocks, size=n)
    members = [np.flatnonzero(block == b) for b in range(n_blocks)]
    seen, edges = set(), []
    for s in sizes:
        s = int(s)
        for _ in range(200):
            if rng.random() < p_within:
                b = int(rng.integers(0, n_blocks))
                pool = members[b]
                if len(pool) < s:
                    continue
                e = tuple(sorted(rng.choice(pool, size=s, replace=False)))
            else:
                e = tuple(sorted(rng.choice(n, size=s, replace=False)))
            if e not in seen:
                break
        seen.add(e)
        edges.append(e)
    return edges


def gen_HWS(rng, n, sizes, p_rewire=0.05):

    seen, edges = set(), []
    for s in sizes:
        s = int(s)
        for _ in range(200):
            start = int(rng.integers(0, n))
            base = [(start + i) % n for i in range(s)]
            e = [
                v if rng.random() >= p_rewire else int(rng.integers(0, n)) for v in base
            ]
            e = tuple(sorted(set(e)))
            if len(e) < s:
                extra = [(start + i) % n for i in range(s, s + 5)]
                for v in extra:
                    if len(e) == s:
                        break
                    if v not in e:
                        e = tuple(sorted(set(e) | {v}))
            if len(e) == s and e not in seen:
                break
        seen.add(e)
        edges.append(e)
    return edges


def gen_FLAG(rng, n, sizes, dim=2, target_degree=12.0):

    import itertools
    import networkx as nx
    from scipy.spatial import cKDTree
    from math import gamma as G, pi

    pts = rng.random((n, dim))
    vol_unit_ball = pi ** (dim / 2.0) / G(dim / 2.0 + 1.0)
    r = (target_degree / ((n - 1) * vol_unit_ball)) ** (1.0 / dim)
    tree = cKDTree(pts)
    pairs = tree.query_pairs(r, output_type="ndarray")

    G_ = nx.Graph()
    G_.add_nodes_from(range(n))
    G_.add_edges_from(map(tuple, pairs))

    smax = int(max(sizes))
    pool = {s: set() for s in range(2, smax + 1)}
    for cl in nx.find_cliques(G_):
        cl = tuple(sorted(cl))
        for s in range(2, min(len(cl), smax) + 1):
            pool[s].update(itertools.combinations(cl, s))

    arr = np.asarray(sizes)
    required = {s: int(np.sum(arr == s)) for s in range(2, smax + 1)}
    deficits = {
        s: required[s] - len(pool[s]) for s in required if len(pool[s]) < required[s]
    }
    if deficits:
        raise RuntimeError(
            f"FLAG clique pool too small at dim={dim}: deficits={deficits}. "
            "Retune target_degree/dim rather than adding non-clique edges."
        )

    by_size = {}
    for s in required:
        cand = list(pool[s])
        idx = rng.choice(len(cand), size=required[s], replace=False)
        by_size[s] = [cand[int(i)] for i in np.atleast_1d(idx)]

    pos = {s: 0 for s in required}
    edges = []
    for s0 in sizes:
        s = int(s0)
        edges.append(by_size[s][pos[s]])
        pos[s] += 1

    return edges


def gen_AFF(rng, n, sizes, alpha=0.5, n_groups=100, mean_membership=3.0):

    group_members: List[List[int]] = [[] for _ in range(n_groups)]
    counts = np.ones(n_groups, dtype=float)
    for v in range(n):
        k = max(1, int(rng.poisson(mean_membership)))
        w = counts**alpha
        w = w / w.sum()
        for g in rng.choice(n_groups, size=min(k, n_groups), replace=False, p=w):
            group_members[int(g)].append(v)
            counts[int(g)] += 1

    seen, edges = set(), []
    gsz = np.array([len(g) for g in group_members], dtype=float)
    for s in sizes:
        s = int(s)
        ok = np.flatnonzero(gsz >= s)
        for _ in range(200):
            if len(ok) == 0:
                e = tuple(sorted(rng.choice(n, size=s, replace=False)))
            else:
                w = gsz[ok] / gsz[ok].sum()
                g = int(rng.choice(ok, p=w))
                e = tuple(sorted(rng.choice(group_members[g], size=s, replace=False)))
            if e not in seen:
                break
        seen.add(e)
        edges.append(e)
    return edges


FAMILIES: Dict[str, Dict] = {
    "RHG": {
        "fn": gen_RHG,
        "param": "sigma",
        "levels": [0.0, 0.15, 0.30],
        "desc": "independent uniform hyperedges (mild weight dispersion)",
    },
    "CL": {
        "fn": gen_CL,
        "param": "gamma",
        "levels": [2.1, 2.5, 3.0],
        "desc": "Chung-Lu soft power-law degrees",
    },
    "HSBM": {
        "fn": gen_HSBM,
        "param": "p_within",
        "levels": [0.4, 0.6, 0.8],
        "desc": "mesoscale blocks (B=5)",
    },
    "HWS": {
        "fn": gen_HWS,
        "param": "p_rewire",
        "levels": [0.02, 0.05, 0.10],
        "desc": "higher-order small world",
    },
    "FLAG": {
        "fn": gen_FLAG,
        "param": "dim",
        "levels": [2, 3, 5],
        "desc": "dyadic-induced (maximal cliques of an RGG)",
    },
    "AFF": {
        "fn": gen_AFF,
        "param": "alpha",
        "levels": [0.0, 0.5, 1.0],
        "desc": "overlapping affiliation groups",
    },
}


def build_corpus(
    seed: int,
    n: int,
    m: int,
    n_real: int,
    families: Sequence[str] = None,
    profile: Dict[int, float] = None,
    level_mode: str = "all",
) -> List[HG]:

    families = list(FAMILIES if families is None else families)
    out: List[HG] = []
    for fam in families:
        spec = FAMILIES[fam]
        fn = spec["fn"]
        levels = list(spec["levels"])
        if level_mode == "central":
            levels = [levels[len(levels) // 2]]
        elif level_mode != "all":
            raise ValueError(
                f"unknown level_mode={level_mode!r}; use 'all' or 'central'"
            )
        for lvl in levels:
            for rep in range(n_real):

                ss = np.random.SeedSequence(
                    [
                        seed,
                        zlib.crc32(fam.encode("utf-8")),
                        int(round(float(lvl) * 1000)),
                        rep,
                    ]
                )
                rng = np.random.default_rng(ss)
                sizes = draw_size_sequence(rng, m, profile)
                edges = canonical(fn(rng, n, sizes, **{spec["param"]: lvl}))
                meta = {
                    "family": fam,
                    "setting": f"{fam}:{spec['param']}={lvl}",
                    "param_name": spec["param"],
                    "param_value": float(lvl),
                    "realization": rep,
                    "seed": seed,
                    "n_target": n,
                    "m_target": m,
                }
                out.append(HG(n, edges, meta))
    return out
