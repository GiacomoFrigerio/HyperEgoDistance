# Recompute the paper tables and paired seed comparisons from saved or fresh results.
# All pair labels and scores in this module refer to parent generative families.

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import squareform

from analysis.six_family import ROOT, CONFIG, GRID, BINARY_GRID, MODES
from analysis_core import validate_matrix
from extension_v4_production.hoext import evaluate, util

DATA = ROOT / "data"
CFG = util.load_config(CONFIG)
SEEDS = util.seeds_for(CFG)
LABELS = np.repeat(CFG["families"], CFG["n_realizations"] * 3)
TABLE1 = ["HEgo-" + m for m in MODES] + ["HNS", "HPD"]
TABLE2 = ["HEgo-hcp", "HNS", "HPD", "ProjEgo-dcp", "WEgo-size_noloop-sp",
          "WEgo-count_noloop-sp", "WEgo-size_loop-sp", "WEgo-count_loop-sp",
          "WEgo-size_loop-scp"]
PAIRS = [("WEgo-size_noloop-sp", "HEgo-hcp")]
BOOT_SEED, DRAWS = 20261019, 1_000_000


def paired(table, left, right, draws=DRAWS):
    delta = (table[left] - table[right]).to_numpy()
    rng = np.random.default_rng(BOOT_SEED)
    values = np.empty(draws)
    for begin in range(0, draws, 10000):
        group = values[begin:begin + 10000]
        group[:] = rng.choice(delta, (len(group), len(delta))).mean(axis=1)
    low, high = np.quantile(values, [0.025, 0.975])
    return dict(left=left, right=right, mean_delta=delta.mean(), low95=low, high95=high,
                wins=(delta > 0).sum(), ties=(delta == 0).sum(), n_seeds=len(delta),
                bootstrap_seed=BOOT_SEED, draws=draws)


def read_archive(path, keys):
    with np.load(path, allow_pickle=False) as a:
        if not np.array_equal(a["seeds"], SEEDS) or not np.array_equal(a["labels"], LABELS):
            raise ValueError(f"Wrong seed or graph order in {path}")
        return {key: [squareform(row) for row in a[key]] for key in keys}


def check_scores(frame):
    required = set(TABLE1 + TABLE2) - {"HNS", "HPD"}
    expected = {(seed, name) for seed in SEEDS for name in required}
    if len(frame) != len(expected) or set(zip(frame.seed, frame.method)) != expected:
        raise ValueError("Expected one score per method and production seed")
    if not (frame.bins == np.where(frame.method == "ProjEgo-dcp", BINARY_GRID, GRID)).all():
        raise ValueError("Unexpected number of bins")
    if not (frame.AUPR.between(0, 1) & frame.ARI.between(-1, 1)).all():
        raise ValueError("Invalid AUPR or ARI")
    wide = frame.pivot(index="seed", columns="method", values=["AUPR", "ARI"])
    for metric in ("AUPR", "ARI"):
        np.testing.assert_array_equal(wide[metric]["HEgo-hp"], wide[metric]["WEgo-size_loop-sp"])


def load_results(runs=None, references=None):
    if runs is None:
        frame = pd.read_csv(DATA / "six_family_scores.csv")
        hcp = read_archive(DATA / "hego_hcp_distances.npz", ["HEgo_hcp"])["HEgo_hcp"]
    else:
        frames, hcp = [], []
        for seed in SEEDS:
            folder = runs / f"seed_{seed}"
            source = pd.read_csv(folder / "scores.csv")
            profiles = pd.read_csv(folder / "profiles.csv")
            if not (source.seed == seed).all() or not (profiles.seed == seed).all():
                raise ValueError(f"Incorrect seed in {folder}")
            np.testing.assert_array_equal(profiles.family, LABELS)
            frames.append(source)
            hcp.append(np.load(folder / "D_HEgo-hcp.npy"))
        frame = pd.concat(frames, ignore_index=True)
    check_scores(frame)
    if references is None:
        matrices = read_archive(DATA / "reference_distances.npz", ["HNS", "HPD"])
    else:
        matrices = {"HNS": [], "HPD": []}
        for seed in SEEDS:
            directory = references / f"seed_{seed}"
            rows = pd.read_csv(directory / "rows.csv")
            if (not rows.rep_seed.eq(seed).all() or not rows.benchmark.eq(CFG["benchmark_name"]).all()):
                raise ValueError(f"Expected production reference results in {directory}")
            for name in matrices:
                matrices[name].append(np.load(directory / f"D_{name}.npy"))
    matrices["HEgo-hcp"] = hcp
    rows = []
    for name, distance_list in matrices.items():
        for seed, D in zip(SEEDS, distance_list, strict=True):
            validate_matrix(D)
            if D.shape != (len(LABELS), len(LABELS)):
                raise ValueError(f"Wrong matrix size for {seed}, {name}")
            result = evaluate.evaluate(D, LABELS)
            if name == "HEgo-hcp":
                stored = frame[(frame.seed == seed) & (frame.method == name)].iloc[0]
                np.testing.assert_allclose([result["AUPR"], result["ARI"]],
                                           [stored.AUPR, stored.ARI], atol=1e-13, rtol=0)
            else:
                rows.append(dict(seed=seed, method=name, bins=0, AUPR=result["AUPR"], ARI=result["ARI"]))
    full = pd.concat([frame, pd.DataFrame(rows)], ignore_index=True)
    return full.sort_values(["seed", "method"]), matrices


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, help="Directory produced by analysis.six_family")
    parser.add_argument("--references", type=Path, help="Production run_A.py results for HNS and HPD")
    parser.add_argument("--out", type=Path, default=Path("outputs/paper"))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    frame, matrices = load_results(args.runs, args.references)
    frame.to_csv(args.out / "by_seed.csv", index=False)
    summary = frame.groupby("method").agg(AUPR=("AUPR", "mean"), AUPR_sd=("AUPR", "std"),
                                           ARI=("ARI", "mean"), ARI_sd=("ARI", "std"),
                                           n_seeds=("seed", "size"))
    for name, order in [("table1_six_family", TABLE1), ("table2", TABLE2)]:
        summary.loc[order].to_csv(args.out / f"{name}.csv")
    wide = frame.pivot(index="seed", columns="method", values="AUPR").sort_index()
    paired_summary = pd.DataFrame([paired(wide, left, right) for left, right in PAIRS])
    paired_summary.to_csv(args.out / "paired_aupr.csv", index=False)
    pd.DataFrame({f"{l} minus {r}": wide[l] - wide[r] for l, r in PAIRS}).to_csv(args.out / "deltas.csv")
    for name, items in matrices.items():
        np.save(args.out / f"mean_{name}.npy", np.mean(items, axis=0))
    print(summary.round(4).to_string())
    print(paired_summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
