# Connect the six-family benchmark to HyperEgo and the reference methods.

from __future__ import annotations

import importlib
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, List, Optional

import numpy as np

from .hgraph import HG

COMMON_MODULE = "ComparingHOs_common"
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _common():

    root = str(PROJECT_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)
    if COMMON_MODULE in sys.modules:
        return sys.modules[COMMON_MODULE]
    old_cwd = os.getcwd()
    try:
        os.chdir(PROJECT_ROOT)
        return importlib.import_module(COMMON_MODULE)
    finally:
        os.chdir(old_cwd)


SIX_FAMILY_BINS = 20


def _he_signature(H, use_h, use_c, use_p):
    C = _common()
    from analysis_core import cdf_counts

    mode = [key for key, keep in zip("hcp", (use_h, use_c, use_p)) if keep]
    features = C.node_feature_table(H)[mode].to_numpy()
    return cdf_counts(features, SIX_FAMILY_BINS)[0]


def _he_distance(a, b):
    if a.shape != b.shape or a.size < 2:
        raise ValueError("Expected CDF counts on the same grid")
    if a[-1] == b[-1]:
        diff = a - b
        return float(np.sqrt(diff @ diff) / a[-1] / np.sqrt(a.size - 1))
    return float(np.linalg.norm(a / a[-1] - b / b[-1]) / np.sqrt(a.size - 1))


def _hpd_signature(H):
    return _common().hyperedge_portrait(H)


def _hpd_distance(a, b):
    return float(_common().hyper_portrait_divergence(a, b))


def _hns_signature(H):
    return np.asarray(_common().feature_vec(H), dtype=float)


def _hns_distance(a, b):
    return float(_common().hns_repo_distance(a, b))


@dataclass
class MethodSpec:
    name: str
    signature: Callable[[HG], Any]
    distance: Callable[[Any, Any], float]


HYPEREGO_VARIANTS = ["h", "c", "p", "hc", "hp", "cp", "hcp"]


def load_methods(
    variants: Optional[List[str]] = None,
    include_hpd: bool = True,
    include_hns: bool = True,
) -> List[MethodSpec]:
    _common()
    methods = [
        MethodSpec(
            f"HyperEgo-{v}",
            lambda H, v=v: _he_signature(H.to_xgi(), "h" in v, "c" in v, "p" in v),
            _he_distance,
        )
        for v in (HYPEREGO_VARIANTS if variants is None else variants)
    ]
    if include_hpd:
        methods.append(MethodSpec("HPD", lambda H: _hpd_signature(H.to_xgi()), _hpd_distance))
    if include_hns:
        methods.append(MethodSpec("HNS", lambda H: _hns_signature(H.to_xgi()), _hns_distance))
    return methods
