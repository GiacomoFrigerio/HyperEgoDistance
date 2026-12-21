# Read configurations, record run metadata, and manage random seeds.

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from typing import Any, Dict, List

import numpy as np

PAPER_SEEDS = [
    123,
    223,
    323,
    423,
    523,
    623,
    723,
    823,
    923,
    1023,
    1123,
    1223,
    1323,
    1423,
    1523,
    1623,
    1723,
    1823,
    1923,
    2023,
]


def load_config(path: str) -> Dict[str, Any]:
    with open(path) as fh:
        cfg = json.load(fh)
    cfg["_config_sha"] = hashlib.sha256(
        json.dumps(cfg, sort_keys=True, default=str).encode()
    ).hexdigest()[:12]
    if "profile" in cfg:
        cfg["profile"] = {int(k): float(v) for k, v in cfg["profile"].items()}
    if "target_counts" in cfg:
        cfg["target_counts"] = {int(k): int(v) for k, v in cfg["target_counts"].items()}
    return cfg


def seeds_for(cfg: Dict[str, Any]) -> List[int]:
    if "seeds" in cfg:
        return list(cfg["seeds"])
    return PAPER_SEEDS[: int(cfg.get("n_seeds", 20))]


def provenance(cfg: Dict[str, Any]) -> Dict[str, Any]:
    try:
        git = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        git = "n/a"
    return {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "git": git,
        "config_sha": cfg.get("_config_sha"),
    }


def ensure_dir(p: str) -> str:
    os.makedirs(p, exist_ok=True)
    return p


def write_provenance(outdir: str, cfg: Dict[str, Any]) -> None:
    with open(os.path.join(ensure_dir(outdir), "provenance.json"), "w") as fh:
        json.dump(
            {"provenance": provenance(cfg), "config": cfg},
            fh,
            indent=2,
            default=str,
        )


class Timer:
    def __init__(self, label: str = ""):
        self.label = label

    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *a):
        self.dt = time.perf_counter() - self.t0
        if self.label:
            print(f"    [{self.label}] {self.dt:.2f}s", flush=True)
