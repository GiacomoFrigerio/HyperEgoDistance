# Plot the five fixed-time distance and memory profiles from the saved lag curves.
# A new run can be read directly from the output of the fixed-time analysis.

from pathlib import Path
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

NAMES = {"contact-high-school": "High school", "contact-primary-school": "Primary school",
         "hospital-lyon": "Hospital", "hypertext-conference": "Hypertext", "sfhh-conference": "SFHH"}
COLORS = ("#226692", "#d27a25", "#358360")


def read_curves(root):
    if root is None:
        return pd.read_csv(Path(__file__).resolve().parents[1] / "data/fixed_time_curves.csv")
    data = []
    for dataset in NAMES:
        for path in (root / dataset).glob("window_*/COMPLETE.json"):
            summary = pd.read_csv(path.parent / "summary.csv").iloc[0]
            series = pd.read_csv(path.parent / "memory_curves.csv")
            data.append(series.assign(dataset=dataset, window_minutes=int(summary.window_minutes)))
    return pd.concat(data, ignore_index=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", type=Path)
    parser.add_argument("--out", type=Path, default=Path("outputs/paper/fig5_interaction-data.pdf"))
    args = parser.parse_args()
    data = read_curves(args.input_root)
    plt.rcParams.update({"pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False,
                         "font.size": 8, "axes.linewidth": .65, "xtick.labelsize": 7, "ytick.labelsize": 7})
    fig, axes = plt.subplots(2, 5, sharex="col", figsize=(10, 4))
    fig.subplots_adjust(left=.07, bottom=.14, right=.985, top=.8, wspace=.44, hspace=.14)
    for k, (name, title) in enumerate(NAMES.items()):
        group = data[data.dataset == name]
        durations = sorted(group.window_minutes.unique())
        if len(durations) != 3:
            raise ValueError(f"{name} requires all three durations")
        top, bottom = axes[:, k]
        top.set_title(f"{chr(97+k)}   {title}", fontsize=9, weight="bold", loc="left", pad=18)
        top.text(.5, 1.035, " / ".join(map(str, durations)) + " min", transform=top.transAxes, ha="center")
        bottom.axhline(0, color="0.35", ls="--", lw=.85, zorder=0)
        for ax, metric in [(top, "empirical_mean_distance"), (bottom, "structural_memory_excess")]:
            for delta, color, label in zip(durations, COLORS, ["Short", "Intermediate", "Long"]):
                part = group[group.window_minutes == delta].sort_values("lag_windows")
                ax.plot(part.tau_hours, part[metric], "o-", color=color, ms=2.1, lw=1.05, label=label)
            ax.set_xlim(left=0)
            ax.tick_params(length=2.5, pad=2)
            ax.locator_params(axis="both", nbins=4)
    axes[0, 0].set_ylabel(r"Distance $\overline{D}_{\Delta}(\tau)$")
    axes[1, 0].set_ylabel(r"Memory excess $\mathcal{M}_{\Delta}(\tau)$")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False)
    fig.text(.53, .028, r"Time separation $\tau$ (hours)", ha="center", fontsize=9)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(args.out, metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
