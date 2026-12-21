# Recreate the six-family HEgo and projection comparisons on a common corpus.

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from analysis_core import cdf_counts, cdf_matrix
from control_core import graph_features
from extension_v4_production.hoext import adapters, evaluate, generators, util
from projection_egodist_baseline.project_egodist import projected_feature_table

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "extension_v4_production/config/prod_A.json"
MODES = ("h", "c", "p", "hc", "hp", "cp", "hcp")
GRID = adapters.SIX_FAMILY_BINS
BINARY_GRID = 10


def node_tables(hg):
    hcp, weighted, _, _ = graph_features(hg.to_dict())
    tables = {"HEgo-" + m: hcp[:, ["hcp".index(c) for c in m]] for m in MODES}
    for rule, features in weighted.items():
        tables[f"WEgo-{rule}-sp"] = features[:, [0, 2]]
    tables["WEgo-size_loop-scp"] = weighted["size_loop"]
    tables["ProjEgo-dcp"] = projected_feature_table(hg)
    return tables


def corpus(seed):
    cfg = util.load_config(CONFIG)
    return generators.build_corpus(seed, cfg["n"], cfg["m"], cfg["n_realizations"],
                                   cfg["families"], cfg["profile"],
                                   level_mode=cfg["level_mode"])


def run_seed(seed, output):
    graphs = corpus(seed)
    dest = output / f"seed_{seed}"
    dest.mkdir(exist_ok=True, parents=True)
    labels = [g.meta["family"] for g in graphs]
    features, profiles, scores = defaultdict(list), [], []
    for i, g in enumerate(graphs):
        sizes = Counter(map(len, g.edges))
        if sizes != {2: 1000, 3: 600, 4: 300, 5: 100} or g.n != 1000:
            raise ValueError(f"Unmatched profile in seed {seed}, graph {i}: {sizes}")
        profiles.append(dict(seed=seed, index=i, family=labels[i], setting=g.meta["setting"],
                             realization=g.meta["realization"], n=g.n, active=g.n_active(), m=g.m,
                             **{f"m{k}": sizes[k] for k in range(2, 6)}))
        for name, table in node_tables(g).items():
            bins = BINARY_GRID if name == "ProjEgo-dcp" else GRID
            features[name].append(cdf_counts(table, bins)[0])
    pd.DataFrame(profiles).to_csv(dest / "profiles.csv", index=False)
    for name, signatures in features.items():
        D, _ = cdf_matrix(signatures, [h.n for h in graphs])
        np.save(dest / f"D_{name}.npy", D)
        metrics = evaluate.evaluate(D, labels)
        scores.append(dict(seed=seed, method=name, bins=BINARY_GRID if name == "ProjEgo-dcp" else GRID,
                           AUPR=metrics["AUPR"], ARI=metrics["ARI"]))
    pd.DataFrame(scores).to_csv(dest / "scores.csv", index=False)
    print(f"Finished {seed}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("outputs/table2"))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--seeds", type=int, nargs="+", default=util.seeds_for(util.load_config(CONFIG)))
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Duplicate seeds")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(run_seed, args.seeds, [args.out] * len(args.seeds)))


if __name__ == "__main__":
    main()
