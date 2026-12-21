# Reproduce the projection-preserving switch, its controls and the four panels of Figure 4.

import argparse
import csv
import itertools
import shutil
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, PathPatch, Polygon
from matplotlib.path import Path as MPath
from matplotlib.ticker import FormatStrFormatter, PercentFormatter
import numpy as np
from scipy.spatial.distance import canberra, pdist, squareform

from analysis_core import PROJECTIONS, cdf_counts, cdf_matrix, projection
from collision import BACKGROUND, record as hub_record
from control_core import TRADE_A, TRADE_B, exact_projection_equal, graph_features, hyper_clustering
from reference_measures import hns, hpd, portrait_distance, row_data
import recover as rc
from uncertainty import bootstrap_ap

RED, GREY, LIGHT = "#A33250", "#4F545C", "#DADDE1"
COL_A, COL_B = "#3D6196", "#C0603A"
CMAP = plt.get_cmap("cividis")
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans", "font.size": 6.5, "axes.labelsize": 7,
    "axes.linewidth": .55, "xtick.labelsize": 6, "ytick.labelsize": 6,
    "legend.fontsize": 6, "pdf.fonttype": 42, "ps.fonttype": 42,
    "savefig.facecolor": "white", "axes.unicode_minus": False,
})


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def simulate_exact_separation(out, modules=12):
    g0 = hub_record(modules, 0)
    x0, w0, _, P0 = graph_features(g0)
    h0 = hns(*row_data(g0["n"], g0["edges"]))
    p0 = hpd(*row_data(g0["n"], g0["edges"])[:2])
    rows = []
    for m in range(modules + 1):
        g = hub_record(modules, m)
        x, w, _, P = graph_features(g)
        exact_projection_equal(P0, P)
        np.testing.assert_array_equal(x0[:, [0, 2]], x[:, [0, 2]])
        sizes, H, binary = row_data(g["n"], g["edges"])
        z = [cdf_counts(a, 20)[0] for a in (x0, x)]
        rows.append({
            "modules_switched": m,
            "fraction_switched": m / modules,
            "HEgo-hcp": float(cdf_matrix(z, [g0["n"]] * 2)[0][0, 1]),
            "HEgo-hp": float(np.abs(x0[:, [0, 2]] - x[:, [0, 2]]).max()),
            "WEgo": max(float(np.abs(w0[k] - w[k]).max()) for k in PROJECTIONS),
            "HNS": float(canberra(h0, hns(sizes, H, binary)) / len(h0)),
            "HPD": portrait_distance(p0, hpd(sizes, H)),
        })
    write_csv(out / "exact_separation.csv", rows)
    return rows


def recovery_level(extra, n_backgrounds, n_per, seed):
    root = np.random.SeedSequence([seed, extra])
    feats = {m: [] for m in rc.METHODS}
    hns_vec, portraits, y, bg = [], [], [], []
    for j, child in enumerate(root.spawn(n_backgrounds)):
        rng = np.random.default_rng(child)
        common = rc.make_background(rng, extra)
        g0 = rc.graph(common, set())
        mats, sc, binary = rc.projected(g0)
        hp = sc["size_loop"][:, [0, 2]]
        ref_counts = rc.pair_counts_by_size(g0)
        for label in (0, 1):
            lo, hi = ((2, 6), (14, 18))[label]
            for i in range(n_per):
                k = int(rng.integers(lo, hi + 1))
                switched = set(rng.choice(rc.M, k, replace=False))
                g = rc.graph(common, switched)
                if rc.pair_counts_by_size(g) != ref_counts:
                    raise AssertionError("A switch changed size-specific pair counts")
                if i == 0:
                    exact_projection_equal(mats, {p: projection(g, p) for p in PROJECTIONS})
                hcp = np.column_stack((hp[:, 0], hyper_clustering(g), hp[:, 1]))
                tables = (hcp, hp, sc["size_noloop"][:, [0, 2]], sc["count_noloop"][:, [0, 2]], binary)
                for name, table in zip(rc.METHODS, tables):
                    feats[name].append(table)
                sizes, H, B = row_data(g["n"], g["edges"])
                hns_vec.append(hns(sizes, H, B))
                portraits.append(hpd(sizes, H))
                y.append(label)
                bg.append(j)
    D = {name: rc.distances(v) for name, v in feats.items()}
    D["HNS"] = squareform(pdist(np.array(hns_vec), lambda a, b: canberra(a, b) / len(a)))
    n = len(portraits)
    Dp = np.zeros((n, n))
    for a, b in itertools.combinations(range(n), 2):
        Dp[a, b] = Dp[b, a] = portrait_distance(portraits[a], portraits[b])
    D["HPD"] = Dp
    return D, np.array(y), np.array(bg)


def simulate_recovery(out, levels=(0, 20, 60), n_backgrounds=30, n_per=6, seed=913117):
    rows = []
    rng = np.random.default_rng(32146)
    for extra in levels:
        D, y, bg = recovery_level(extra, n_backgrounds, n_per, seed)
        for name, d in D.items():
            for r in rc.scores(d, y, bg):
                lo, hi = bootstrap_ap(d, y, bg, r["task"] == "within_background", rng)
                rows.append(dict(extra_groups=extra, method=name, low95=lo, high95=hi, **r))
    write_csv(out / "recovery.csv", rows)
    (out / "recovery_config.json").write_text(json.dumps(dict(
        levels=list(levels), backgrounds=n_backgrounds, per_class=n_per, seed=seed,
        modules=rc.M, nodes=rc.N, bootstrap_seed=32146, bootstrap_draws=1000, bins=20), indent=2))
    return rows


def style(ax):
    ax.spines[["right", "top"]].set_visible(False)
    ax.tick_params(direction="out", length=2.4, width=.55, pad=2)
    ax.yaxis.grid(True, color=LIGHT, lw=.48)
    ax.set_axisbelow(True)


POS = {}
for k, (i, o) in enumerate(((0, 5), (1, 4), (2, 3))):
    a = np.deg2rad(90 - 120 * k)
    u = np.array([np.cos(a), np.sin(a)])
    POS[i], POS[o] = .27 * u, -u


def draw_faces(ax, faces, col):
    for f in faces:
        if set(f) == {3, 4, 5}:
            t = np.linspace(0, 2 * np.pi, 90)
            disc = np.c_[1.22 * np.cos(t), 1.22 * np.sin(t)]
            tri = np.array([POS[v] for v in (3, 4, 5)] + [POS[3]])
            u, v = tri[1] - tri[0], tri[2] - tri[0]
            if u[0] * v[1] - u[1] * v[0] > 0:
                tri = tri[::-1]
            codes = [MPath.MOVETO] + [MPath.LINETO] * 89 + [MPath.MOVETO] + [MPath.LINETO] * 2 + [MPath.CLOSEPOLY]
            ax.add_patch(PathPatch(MPath(np.vstack([disc, tri]), codes), fc=col, alpha=.2, ec="none", zorder=0))
        else:
            ax.add_patch(Polygon([POS[v] for v in f], fc=col, alpha=.45, ec="none", zorder=0))


def octahedron(ax, faces=None, col=None, full=False):
    if faces:
        draw_faces(ax, faces, col)
        table = list(faces) + (list(BACKGROUND) if full else [])
        c = hyper_clustering({"n": 7 if full else 6, "edges": table})
    points = dict(POS)
    if full:
        points[6] = np.array([0., -1.79])
        for a, b, control1, control2 in ((1, 3, 1.6, .75), (2, 4, -1.6, -.75)):
            verts = [points[a], points[b], (control1, -.6), (control1, -1.55), points[6],
                     (control2, -1.28), (control2, -.65), points[a]]
            path = MPath(verts, [MPath.MOVETO, MPath.LINETO] + [MPath.CURVE4]*6)
            ax.add_patch(PathPatch(path, fc="#ae77bf", ec="#59326b", lw=.65, alpha=.42, zorder=.7))
        ax.plot([0, 0], [-1, -1.79], lw=1.6, color="#794394")
    for a, b in itertools.combinations(range(6), 2):
        if a + b != 5:
            ax.plot(*np.array([POS[a], POS[b]]).T, color="#303644", lw=.57, zorder=1)
    for i, point in points.items():
        fc = "white" if not faces else CMAP(np.clip(3*c[i] - 2, 0, 1))
        ax.add_patch(Circle(point, .127, fc=fc, ec="#182534", lw=.5, zorder=3))
        ax.text(*point, str(i + 1), ha="center", va="center", fontsize=5.8, zorder=4,
                color="k" if not faces or c[i] > .8 else "white")
    ax.set(xlim=(-1.36, 1.36), ylim=(-2 if full else -1.28, 1.28), aspect="equal")
    ax.axis("off")


def panel_a(fig):
    for x, faces, colour, state in ((.098, TRADE_A, COL_A, "A"), (.261, None, None, "Projection"),
                                    (.424, TRADE_B, COL_B, "B")):
        octahedron(fig.add_axes([x-.078, .766, .156, .17]), faces, colour)
        fig.text(x, .745, state, ha="center", fontsize=7)
        if faces:
            octahedron(fig.add_axes([x-.082, .535, .164, .194]), faces, colour, full=True)
            fig.text(x, .515, "Module " + state, ha="center", fontsize=7)
            fig.add_artist(FancyArrowPatch((x, .741), (x, .714), transform=fig.transFigure,
                                           arrowstyle="-|>", mutation_scale=7, color=GREY, lw=.7))
    for a, b in ((.17, .201), (.352, .321)):
        fig.add_artist(FancyArrowPatch((a, .85), (b, .85), transform=fig.transFigure,
                                       arrowstyle="-|>", mutation_scale=7, color=GREY, lw=.7))
    fig.text(.261, .689, "Shared hyperedges", ha="center", fontsize=6.6, color="#59326b")
    fig.text(.261, .659, "{2, 4, 7}, {3, 5, 7}", ha="center", fontsize=6.3)
    fig.text(.261, .634, "{6, 7}", ha="center", fontsize=6.3)
    cax = fig.add_axes([.232, .94, .058, .009])
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=CMAP, norm=plt.Normalize(2/3, 1)), cax=cax,
                      orientation="horizontal", ticks=[2/3, 1])
    cb.ax.set_xticklabels(["2/3", "1"], fontsize=5.5)
    cb.outline.set_linewidth(.4)
    cb.ax.tick_params(length=1.5, width=.4, pad=1)
    cax.text(.5, 1.6, "$c_i$", transform=cax.transAxes, ha="center", fontsize=7)


def panel_c(ax):
    ax.set(xlim=(0, 10), ylim=(0, 8), aspect="equal")
    ax.axis("off")
    for x, label in [(2.25, "Few switched"), (7.75, "Many switched")]:
        ax.text(x, 7.72, label, fontsize=7.5, ha="center")
    theta = np.pi/2 + np.arange(5) * 2*np.pi/5
    for j, y in enumerate([6, 2.2]):
        ax.text(.28, y, r"$\beta_%d$" % (j+1), va="center", ha="center", fontsize=8)
        ax.annotate("", (6.14, y), (3.86, y), arrowprops=dict(arrowstyle="<->", lw=.8, color=GREY))
        ax.text(5, y+.22, "Same background", ha="center", fontsize=5.8)
        tree = [(0,1),(1,2),(2,3),(3,4)] if not j else [(0,1),(0,4),(1,2),(2,3)]
        extra = [(1,2),(3,4)] if not j else [(0,2),(1,4)]
        for k, x in enumerate([2.25, 7.75]):
            pts = np.stack([x + 1.09*np.cos(theta), y + 1.09*np.sin(theta)], axis=1)
            for u, v in tree:
                ax.plot(*pts[[u,v]].T, color=GREY, lw=.85, zorder=0)
            for i, p in enumerate(pts):
                colour = "#f4c6a9" if ((i == 3-j) != bool(k)) else "#b9d1ec"
                ax.add_patch(Circle(p, .345, fc=colour, ec="#324054", lw=.6, zorder=1))
            for u, v in extra:
                ax.plot(*pts[[u,v]].T, color="#268b7d", lw=5, alpha=.35, solid_capstyle="round", zorder=2)
            ax.plot(*pts.T, ".", color="#232c36", ms=2.1, zorder=3)
    ax.annotate("", (2.25, 4.82), (2.25, 3.64), arrowprops=dict(arrowstyle="<->", color=RED, lw=1))
    ax.text(2.49, 4.2, "Same\nregime", va="center", color=RED, fontsize=6)
    for x, c, t in [(.6, "#b9d1ec", "Module A"), (3.02, "#f4c6a9", "Module B")]:
        ax.add_patch(Circle((x, .28), .15, fc=c, ec="#324054", lw=.55))
        ax.text(x+.27, .28, t, va="center", fontsize=6.2)
    for x, c, t, lw in [(5.11, GREY, "Tree", 1), (6.74, "#75b5ac", "Extra hyperedges", 4)]:
        ax.plot([x, x+.38], [.28, .28], lw=lw, color=c, solid_capstyle="round")
        ax.text(x+.53, .28, t, va="center", fontsize=6.2)


def panel_b(ax, rows):
    for k in ("HNS", "HPD", "WEgo", "HEgo-hp"):
        if any(float(r[k]) != 0 for r in rows):
            raise ValueError(f"{k} is nonzero")
    x = np.array([float(r["fraction_switched"]) for r in rows])
    ax.plot(x, [float(r["HEgo-hcp"]) for r in rows], color=RED, marker="o", ms=2.6, lw=1,
            label="HEgo-$hcp$")
    ax.axhline(0, color=GREY, ls=(0, (1.2, 1.8)), lw=1.1, label="Projections, HEgo-$hp$, HNS, HPD")
    style(ax)
    ax.set(xlim=(-.02, 1.02), ylim=(-.012, .27), xticks=[0, .25, .5, .75, 1],
           xlabel="Modules switched from A to B", ylabel="Distance from the all-A hypergraph")
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.legend(loc="upper left", frameon=False, borderaxespad=.3, handlelength=2.4)


def panel_d(ax, rows):
    def series(method):
        rs = sorted((r for r in rows if r["method"] == method and r["task"] == "across_backgrounds"),
                    key=lambda r: int(r["extra_groups"]))
        return np.array([[float(r[k]) for k in ("extra_groups", "AUPR", "low95", "high95", "prevalence")]
                         for r in rs]).T
    x, y, lo, hi, base = series("HEgo-hcp")
    for m in ("Binary", "WEgo-count", "WEgo-size", "HEgo-hp", "HNS"):
        if np.abs(series(m)[1] - base).max() > 1e-12:
            raise ValueError(f"{m} differs from prevalence")
    ax.errorbar(x, y, yerr=np.maximum(0, [y - lo, hi - y]), fmt="o-", ms=3.2, color=RED, lw=1,
                capsize=2, capthick=.7, label="HEgo-$hcp$", zorder=3)
    ax.axhline(base[0], color=GREY, ls=(0, (1.2, 1.8)), lw=1.1, label="Projections, HEgo-$hp$, HNS")
    ax.plot(x, series("HPD")[1], ls="none", marker="s", mfc="white", mec=GREY, mew=.8, ms=3.5, label="HPD", zorder=4)
    style(ax)
    ax.set(xlim=(-4, 66), ylim=(min(.44, float(lo.min())-.03), 1.04), xticks=x, yticks=[.5, .6, .7, .8, .9, 1],
           xlabel="Extra hyperedges between modules, $R$", ylabel="AUPR, different-regime pairs")
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    h, n = ax.get_legend_handles_labels()
    ax.legend(h[::-1], n[::-1], loc="lower left", bbox_to_anchor=(.02, .14), frameon=False,
              borderaxespad=.3, handlelength=2.4)


def figure(b_rows, c_rows, out):
    fig = plt.figure(figsize=(7.2, 6.7))
    panel_a(fig)
    panel_b(fig.add_axes([.603, .598, .36, .34]), b_rows)
    panel_c(fig.add_axes([.012, .04, .505, .435]))
    panel_d(fig.add_axes([.603, .107, .36, .34]), c_rows)
    for x, y, k in ((.01, .956, "a"), (.53, .956, "b"), (.01, .47, "c"), (.53, .47, "d")):
        fig.text(x, y, k, weight="bold", fontsize=9, va="bottom")
    md = {"Creator": None, "Producer": None, "CreationDate": None, "ModDate": None}
    fig.savefig(out / "fig_projections.pdf", metadata=md)
    fig.savefig(out / "fig_projections.png", dpi=600, metadata={"Software": None})
    plt.close(fig)
    shutil.copyfile(out / "fig_projections.pdf", out / "fig4_projection_blind.pdf")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("outputs/paper"))
    p.add_argument("--cache", type=Path, default=Path("outputs/switch"))
    p.add_argument("--recompute", action="store_true")
    p.add_argument("--backgrounds", type=int, default=30)
    p.add_argument("--per-class", type=int, default=6)
    p.add_argument("--seed", type=int, default=913117)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.backgrounds < 2 or a.per_class < 2:
        p.error("Use at least two backgrounds and two samples per regime")
    stored = Path(__file__).resolve().parent / "data/switch"
    key = dict(backgrounds=a.backgrounds, per_class=a.per_class, seed=a.seed,
               levels=[0, 20, 60], modules=rc.M, nodes=rc.N, bins=20,
               bootstrap_seed=32146, bootstrap_draws=1000)
    def matches(root):
        config = root / "recovery_config.json"
        return (config.exists() and json.loads(config.read_text()) == key
                and all((root / name).is_file() for name in ["exact_separation.csv", "recovery.csv"]))
    if a.cache.resolve() == stored.resolve():
        p.error("Use a separate cache directory for new simulations")
    if a.recompute or not (matches(a.cache) or matches(stored)):
        a.cache.mkdir(parents=True, exist_ok=True)
        simulate_exact_separation(a.cache)
        simulate_recovery(a.cache, n_backgrounds=a.backgrounds, n_per=a.per_class, seed=a.seed)
    root = a.cache if matches(a.cache) else stored
    fb, fc = root / "exact_separation.csv", root / "recovery.csv"
    figure(read_csv(fb), read_csv(fc), a.out)


if __name__ == "__main__":
    main()
