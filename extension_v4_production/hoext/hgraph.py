# Store benchmark hypergraphs and convert them to XGI objects.

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np


@dataclass
class HG:

    n: int
    edges: List[Tuple[int, ...]]
    meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def m(self) -> int:
        return len(self.edges)

    def sizes(self) -> np.ndarray:
        return np.array([len(e) for e in self.edges], dtype=int)

    def degrees(self) -> np.ndarray:
        d = np.zeros(self.n, dtype=int)
        for e in self.edges:
            for v in e:
                d[v] += 1
        return d

    def n_active(self) -> int:
        return int((self.degrees() > 0).sum())

    def edge_list(self) -> List[List[int]]:
        return [list(e) for e in self.edges]

    def to_xgi(self):
        import xgi

        H = xgi.Hypergraph()
        H.add_nodes_from(range(self.n))
        H.add_edges_from(self.edge_list())
        return H

    def to_dict(self) -> Dict[str, Any]:
        return {"n": self.n, "edges": self.edge_list(), "meta": self.meta}


def canonical(
    edges: Iterable[Sequence[int]], drop_singletons: bool = True
) -> List[Tuple[int, ...]]:

    seen = set()
    out: List[Tuple[int, ...]] = []
    for e in edges:
        t = tuple(sorted(set(int(v) for v in e)))
        if drop_singletons and len(t) < 2:
            continue
        if t in seen:
            continue
        seen.add(t)
        out.append(t)
    return out


def save_hgs(path: str, hgs: List[HG]) -> None:
    with open(path, "w") as fh:
        for h in hgs:
            fh.write(json.dumps(h.to_dict()) + "\n")
