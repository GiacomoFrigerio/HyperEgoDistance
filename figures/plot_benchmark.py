# Plot benchmark scores and distance matrices directly from saved results.
# Error bars show variation across seeds; matrix colours show the saved distances.

from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_scores(paths, methods):
    table = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    required = {"method", "AUPR", "rep_seed"}
    if not required <= set(table.columns):
        raise ValueError(f"Results must contain {sorted(required)}")
    table = table[table.method.isin(methods)].copy()
    if table.empty or set(table.method) != set(methods):
        raise ValueError("Some requested methods are missing")
    if "benchmark" in table and table.benchmark.nunique() != 1:
        raise ValueError("Select results for one benchmark at a time")
    if table.duplicated(["method", "rep_seed"]).any():
        raise ValueError("Duplicate method/seed results; supply each run once")
    seeds = [set(table.loc[table.method.eq(m), "rep_seed"]) for m in methods]
    if any(s != seeds[0] for s in seeds[1:]):
        raise ValueError("All methods must have results for the same seeds")
    table["AUPR"] = pd.to_numeric(table.AUPR, errors="raise")
    if not np.isfinite(table.AUPR).all() or not table.AUPR.between(0, 1).all():
        raise ValueError("AUPR must be finite and between zero and one")
    return table


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", type=Path, nargs="+", required=True)
    p.add_argument("--methods", nargs="+", default=["HyperEgo-hcp", "HPD", "HNS"])
    p.add_argument("--run-dir", type=Path)
    p.add_argument("--output", type=Path, default=Path("outputs/benchmark.pdf"))
    a = p.parse_args()
    table = load_scores(a.results, a.methods)
    summary = (
        table.groupby("method").AUPR.agg(["mean", "std", "count"]).reindex(a.methods)
    )
    plt.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    n = len(a.methods) + 1 if a.run_dir else 1
    fig, axes = plt.subplots(
        1, n, figsize=(3.5 * n, 3.3), squeeze=False, layout="constrained"
    )
    ax = axes[0, 0]
    ax.bar(
        range(len(summary)),
        summary["mean"],
        yerr=summary["std"].fillna(0),
        capsize=3,
        color="#4387ac",
        width=0.65,
    )
    ax.set_xticks(range(len(summary)), a.methods, rotation=35, ha="right")
    ax.set(
        ylabel="Family AUPR",
        ylim=(0, 1.08),
        title=f'{int(summary["count"].iloc[0])} seed(s)',
    )
    for i, mean in enumerate(summary["mean"]):
        ax.text(i, min(mean + 0.035, 1.04), f"{mean:.3f}", ha="center", fontsize=9)
    if a.run_dir:
        labels_file = a.run_dir / "tables/labels.csv"
        labels = (
            pd.read_csv(labels_file)["family"].to_numpy()
            if labels_file.exists()
            else None
        )
        for ax, method in zip(axes[0, 1:], a.methods):
            candidates = [
                a.run_dir / "matrices" / f"{method}.npy",
                a.run_dir / f"D_{method}.npy",
            ]
            path = next((path for path in candidates if path.is_file()), None)
            if path is None:
                raise FileNotFoundError(
                    f"No saved matrix for {method} under {a.run_dir}"
                )
            matrix = np.load(path, allow_pickle=False)
            if (
                matrix.ndim != 2
                or matrix.shape[0] != matrix.shape[1]
                or not np.isfinite(matrix).all()
            ):
                raise ValueError(f"{path}: expected a finite square matrix")
            if (
                not np.allclose(matrix, matrix.T)
                or not np.allclose(matrix.diagonal(), 0)
                or (matrix < 0).any()
            ):
                raise ValueError(f"{path}: invalid distance matrix")
            if labels is not None:
                if len(labels) != len(matrix):
                    raise ValueError("Labels and matrix have different sizes")
                order = np.argsort(labels, kind="stable")
                matrix = matrix[np.ix_(order, order)]
                ordered = labels[order]
                starts = np.r_[0, np.flatnonzero(ordered[1:] != ordered[:-1]) + 1]
                ends = np.r_[starts[1:], len(ordered)]
                ax.set_xticks(
                    (starts + ends - 1) / 2, ordered[starts], rotation=45, ha="right"
                )
                ax.set_yticks((starts + ends - 1) / 2, ordered[starts])
                for start in starts[1:]:
                    ax.axhline(start - 0.5, color="white", lw=0.7)
                    ax.axvline(start - 0.5, color="white", lw=0.7)
            else:
                ax.set(xlabel="Hypergraph", ylabel="Hypergraph")
            im = ax.imshow(matrix, cmap="viridis", vmin=0, interpolation="nearest")
            ax.set_title(method)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.output, dpi=300)
    plt.close(fig)
    summary.to_csv(a.output.with_suffix(".csv"))
    print("Saved", a.output)


if __name__ == "__main__":
    main()
