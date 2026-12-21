# Count the realized hyperedges in each three-family matched-resource realization.

import argparse
from collections import Counter
import json
from pathlib import Path

import pandas as pd

from ComparingHOs_multiseed import build_resource_dataset, RESOURCE_COUNTS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("outputs/matched_profiles.csv"))
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    seeds = json.loads((root / "configs/seeds.json").read_text())["synthetic"]
    rows = []
    for seed in seeds:
        graphs, labels, _, _ = build_resource_dataset(1000, 5, seed)
        for i, (g, family) in enumerate(zip(graphs, labels)):
            counts = Counter(map(len, g.edges.members()))
            if counts != RESOURCE_COUNTS or g.num_nodes != 1000:
                raise ValueError(f"Unmatched profile in seed {seed}, graph {i}: {counts}")
            rows.append(dict(seed=seed, index=i, family=family, realization=i % 5,
                             n=g.num_nodes, active=sum(d > 0 for d in g.nodes.degree.aslist()),
                             m=g.num_edges, **{f"m{s}": counts[s] for s in sorted(counts)}))
    args.out.parent.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(rows).to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
