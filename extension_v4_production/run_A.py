# Run the six-family benchmark for one seed.

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from hoext import adapters, evaluate, generators, util
from hoext.hgraph import save_hgs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--outdir", default="results/A")
    ap.add_argument("--save-hypergraphs", action="store_true")
    a = ap.parse_args()

    cfg = util.load_config(a.config)
    seed_dir = util.ensure_dir(os.path.join(a.outdir, f"seed_{a.seed}"))
    util.write_provenance(seed_dir, cfg)

    print(
        f"[A] seed={a.seed} N={cfg['n']} M={cfg['m']} "
        f"families={cfg['families']} reals={cfg['n_realizations']}"
    )

    with util.Timer("generate"):
        hgs = generators.build_corpus(
            seed=a.seed,
            n=cfg["n"],
            m=cfg["m"],
            n_real=cfg["n_realizations"],
            families=cfg["families"],
            profile=cfg.get("profile"),
            level_mode=cfg.get("level_mode", "all"),
        )
    print(
        f"    {len(hgs)} hypergraphs; "
        f"m in [{min(h.m for h in hgs)}, {max(h.m for h in hgs)}]; "
        f"active nodes in [{min(h.n_active() for h in hgs)}, "
        f"{max(h.n_active() for h in hgs)}]"
    )

    if a.save_hypergraphs:
        save_hgs(os.path.join(seed_dir, "corpus.jsonl"), hgs)

    methods = adapters.load_methods(variants=cfg.get("hyperego_variants"))
    labels = [h.meta["family"] for h in hgs]

    rows, timings = [], {}
    for meth in methods:
        with util.Timer(meth.name) as tm:
            D = evaluate.pairwise_matrix(meth, hgs)
        timings[meth.name] = tm.dt
        np.save(os.path.join(seed_dir, f"D_{meth.name}.npy"), D)
        res = evaluate.evaluate(D, labels, linkage_method=cfg.get("linkage", "average"))
        rows.append(dict(benchmark=cfg["benchmark_name"], rep_seed=a.seed, method=meth.name, **res))

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(seed_dir, "rows.csv"), index=False)
    pd.Series(timings).to_csv(os.path.join(seed_dir, "timings.csv"), header=["seconds"])

    fam = df.set_index("method").AUPR.sort_values(ascending=False)
    print("\n    family AUPR this seed:")
    for k, v in fam.items():
        print(f"      {k:16s} {v:.4f}")
    print(f"\n[A] wrote {seed_dir}/rows.csv ({len(df)} rows)")


if __name__ == "__main__":
    main()
