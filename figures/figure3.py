# Assemble Figure 3 from the three archived ER-CM-WS rows and the six-family matrices.
# Each lower panel uses all 20 seeds, including both scores and dissimilarities.

import argparse
from io import BytesIO
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pypdf import PdfReader, PdfWriter, Transformation

from analysis.report import DATA, CFG, load_results

WIDTH, HEIGHT = 1323.0249, 372
NAMES = ["HEgo-hcp", "HPD", "HNS"]


def bottom_row(scores, matrices):
    plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42, "axes.linewidth": 1})
    fig = plt.figure(figsize=(WIDTH / 72, HEIGHT / 72))
    def axes(left, bottom, w, h):
        return fig.add_axes([left / WIDTH, bottom / HEIGHT, w / WIDTH, h / HEIGHT])
    ax = axes(62, 102, 173, 194)
    series = scores.groupby("method").AUPR.agg(["mean", "std"]).loc[NAMES]
    ax.bar(range(3), series["mean"], yerr=series["std"], width=.66,
           color="#1f77b4", edgecolor="black", linewidth=1.1, capsize=3)
    for k, (mu, sd) in enumerate(series.itertuples(index=False, name=None)):
        ax.text(k, mu + sd + .025, f"{mu:.3f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(3), ["HEgo-$hcp$", "HPD", "HNS"], rotation=35, ha="right")
    ax.set(ylim=(0, 1.05), ylabel="AUPR")
    ax.spines[["top", "right"]].set_visible(False)
    for method, x in zip(NAMES, [289, 648, 1008]):
        matrix = np.mean(matrices[method], axis=0)
        ax = axes(x, 65, 236, 236)
        im = ax.imshow(matrix / matrix.max(), cmap="viridis", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(method if method != "HEgo-hcp" else "HEgo-$hcp$", pad=9)
        ax.set(xlabel="Hypergraph", ylabel="Hypergraph")
        ticks = np.arange(7, 90, 15)
        ax.set_xticks(ticks, CFG["families"], ha="right", rotation=45, fontsize=9)
        ax.set_yticks(ticks, CFG["families"], fontsize=9)
        for k in range(5, 90, 5):
            color, width = ("black", 1.15) if k % 15 == 0 else ("white", .45)
            ax.axhline(k - .5, color=color, lw=width, alpha=.30 if color=="white" else 1)
            ax.axvline(k - .5, color=color, lw=width, alpha=.30 if color=="white" else 1)
        cb = fig.colorbar(im, cax=axes(x + 15 + 236, 65, 11.8, 236))
        cb.set_label("Normalized mean dissimilarity", fontsize=9)
        cb.ax.tick_params(labelsize=8)
    stream = BytesIO()
    fig.savefig(stream, format="pdf", dpi=360, metadata={"CreationDate": None})
    plt.close(fig)
    stream.seek(0)
    return stream


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("outputs/paper/fig3_benchmark-full.pdf"))
    parser.add_argument("--runs", type=Path)
    parser.add_argument("--references", type=Path)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    scores, matrices = load_results(args.runs, args.references)
    top = PdfReader(DATA / "three_family_panels.pdf").pages[0]
    bottom = PdfReader(bottom_row(scores, matrices)).pages[0]
    result = PdfWriter()
    page = result.add_blank_page(WIDTH, HEIGHT + float(top.mediabox.height))
    page.merge_transformed_page(top, Transformation().translate(0, HEIGHT))
    page.merge_page(bottom)
    result.add_metadata({"/Title": "Generative-family recovery across synthetic benchmarks"})
    result.write(args.out)
    print(args.out)


if __name__ == "__main__":
    main()
