# Run the parameter, size, and matched-resource benchmarks across random seeds.
# Every comparison method receives the same hypergraphs within a seed.

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd

import ComparingHOs_common as C

C.setup_agostinelli_imports()
hns_repo_distance = C.hns_repo_distance

from hypergraph_distances import (
    feature_vec,
    hyperedge_portrait,
    hyper_portrait_divergence,
)

PARAM_VARIANTS = {
    "ER": [(3.0, 1.5, 0.8), (4.0, 2.0, 1.0), (5.0, 2.5, 1.3)],
    "CM": [(3.0, 1.8, 1.0), (4.0, 2.4, 1.4), (5.0, 3.0, 1.8)],
    "WS": [(0.020, 0.060, 0.120), (0.040, 0.120, 0.220), (0.070, 0.200, 0.320)],
}

SIZE_PARAMS = {
    "ER": (4.0, 2.0, 1.0),
    "CM": (4.0, 2.4, 1.4),
    "WS": (0.040, 0.120, 0.220),
}
SIZE_LIST = [1000, 1500, 2000]

RESOURCE_COUNTS = {2: 2000, 3: 800, 4: 350}
RESOURCE_WS_REWIRING = (0.20, 0.20, 0.20)
RESOURCE_CM_GAMMA = 2.7

CM_GAMMA = 2.5


def build_parameter_dataset(N: int, n_per_cell: int, seed: int):

    rng = np.random.default_rng(seed)
    Hs, family, setting, size = [], [], [], []
    for fam, variants in PARAM_VARIANTS.items():
        for vi, params in enumerate(variants):
            sub_seed = int(rng.integers(1_000_000_000))
            if fam == "ER":
                batch = C.generate_er_family(
                    n_per_cell, N, C.scaled_er_ps(N, params), seed=sub_seed
                )
            elif fam == "CM":
                batch = C.generate_cm_family(
                    n_per_cell,
                    N,
                    params,
                    gamma=CM_GAMMA,
                    cutoff=max(18, N // 20),
                    seed=sub_seed,
                )
            else:
                batch = C.generate_ws_family(n_per_cell, N, params, seed=sub_seed)
            Hs.extend(batch)
            family.extend([fam] * len(batch))
            setting.extend([f"{fam}-v{vi}"] * len(batch))
            size.extend([N] * len(batch))
    return Hs, np.array(family), np.array(setting), np.array(size)


def build_size_dataset(n_per_cell: int, seed: int, sizes: Sequence[int] = SIZE_LIST):

    rng = np.random.default_rng(seed)
    Hs, family, setting, size = [], [], [], []
    for fam, params in SIZE_PARAMS.items():
        for N in sizes:
            sub_seed = int(rng.integers(1_000_000_000))
            if fam == "ER":
                batch = C.generate_er_family(
                    n_per_cell, N, C.scaled_er_ps(N, params), seed=sub_seed
                )
            elif fam == "CM":
                batch = C.generate_cm_family(
                    n_per_cell,
                    N,
                    params,
                    gamma=CM_GAMMA,
                    cutoff=max(18, N // 20),
                    seed=sub_seed,
                )
            else:
                batch = C.generate_ws_family(n_per_cell, N, params, seed=sub_seed)
            Hs.extend(batch)
            family.extend([fam] * len(batch))
            setting.extend([f"{fam}-N{N}"] * len(batch))
            size.extend([N] * len(batch))
    return Hs, np.array(family), np.array(setting), np.array(size)


def build_resource_dataset(N: int, n_per_cell: int, seed: int):

    import matched_generators as CAMP

    rng = np.random.default_rng(seed)
    Hs, family, setting, size = [], [], [], []
    for fam in ("ER", "CM", "WS"):
        for _ in range(n_per_cell):
            s = int(rng.integers(1_000_000_000))
            if fam == "ER":
                H = CAMP.generate_er_exact(N=N, m_by_size=RESOURCE_COUNTS, seed=s)
            elif fam == "CM":
                H = CAMP.generate_cm_exact(
                    N=N, m_by_size=RESOURCE_COUNTS, seed=s, gamma=RESOURCE_CM_GAMMA
                )
            else:
                H = CAMP.generate_ws_exact(
                    N=N,
                    m_by_size=RESOURCE_COUNTS,
                    rewiring_by_size=RESOURCE_WS_REWIRING,
                    seed=s,
                )
            Hs.append(C.add_all_nodes(H, N))
            family.append(fam)
            setting.append(fam)
            size.append(N)
    return Hs, np.array(family), np.array(setting), np.array(size)


BUILDERS = {
    "parameters": build_parameter_dataset,
    "sizes": build_size_dataset,
    "resource": build_resource_dataset,
}


def validate_dataset(Hs) -> pd.DataFrame:

    rows = []
    for i, H in enumerate(Hs):
        ed = C.get_edge_dict(H)
        sizes: Dict[int, int] = {}
        for e in ed.values():
            sizes[len(e)] = sizes.get(len(e), 0) + 1
        deg = C.node_degree_dict(H)
        iso = sum(1 for v in deg.values() if v == 0)
        rows.append(
            {
                "index": i,
                "num_nodes": len(deg),
                "num_edges": len(ed),
                "m2": sizes.get(2, 0),
                "m3": sizes.get(3, 0),
                "m4": sizes.get(4, 0),
                "total_incidence": sum(len(e) for e in ed.values()),
                "isolated": iso,
            }
        )
    return pd.DataFrame(rows)


def compute_all_distances(
    Hs,
    methods: Sequence[str],
    bins_1d: int,
    bins_2d: int,
    bins_3d: int,
    verbose: bool = True,
) -> Dict[str, np.ndarray]:

    out: Dict[str, np.ndarray] = {}
    n = len(Hs)

    hyper_modes = [m.split("-", 1)[1] for m in methods if m.startswith("HyperEgo-")]

    def sig_block(modes, fn, prefix):
        for mode in modes:
            t0 = time.time()
            sigs = [
                fn(
                    H,
                    mode=mode,
                    bins_1d=bins_1d,
                    bins_2d=bins_2d,
                    bins_3d=bins_3d,
                ).ravel()
                for H in Hs
            ]
            D = np.zeros((n, n))
            for i in range(n):
                for j in range(i + 1, n):
                    d = C.signature_distance(sigs[i], sigs[j])
                    D[i, j] = D[j, i] = d
            out[f"{prefix}{mode}"] = D
            if verbose:
                print(f"    {prefix}{mode:<4} {time.time() - t0:6.1f}s", flush=True)

    sig_block(hyper_modes, C.hyper_ego_signature, "HyperEgo-")

    if "HNS" in methods:
        t0 = time.time()
        feats = [np.asarray(feature_vec(H), dtype=float) for H in Hs]
        out["HNS"] = C.pairwise_from_items(
            feats,
            hns_repo_distance,
            "HNS",
            verbose=False,
        )
        if verbose:
            print(f"    HNS       {time.time() - t0:6.1f}s", flush=True)

    if "HPD" in methods:
        t0 = time.time()
        portraits = [hyperedge_portrait(H) for H in Hs]
        out["HPD"] = C.pairwise_from_items(
            portraits,
            hyper_portrait_divergence,
            "HPD",
            verbose=False,
        )
        if verbose:
            print(f"    HPD       {time.time() - t0:6.1f}s", flush=True)
    return out


def run_one_seed(args, benchmark: str, seed: int, out_root: Path) -> pd.DataFrame:
    print(f"\n[{C.now_string()}] === {benchmark.upper()} | seed={seed} ===", flush=True)
    t_start = time.time()

    if benchmark == "parameters":
        Hs, fam, sub, size = build_parameter_dataset(args.N, args.n_per_cell, seed)
    elif benchmark == "sizes":
        Hs, fam, sub, size = build_size_dataset(args.n_per_cell, seed)
    else:
        Hs, fam, sub, size = build_resource_dataset(args.N, args.n_per_cell, seed)

    print(
        f"  generated {len(Hs)} hypergraphs in {time.time() - t_start:.1f}s", flush=True
    )

    seed_dir = C.ensure_dir(out_root / benchmark / f"seed_{seed}")
    tables = C.ensure_dir(seed_dir / "tables")

    val = validate_dataset(Hs)
    val.to_csv(tables / "validation.csv", index=False)
    n_iso = int(val["isolated"].sum())
    print(
        f"  validation: {n_iso} isolated nodes total",
        flush=True,
    )
    if benchmark == "resource":
        ok = bool(
            (val["m2"] == 2000).all()
            and (val["m3"] == 800).all()
            and (val["m4"] == 350).all()
        )
        print(f"  exact resource matching: {'OK' if ok else 'VIOLATED'}", flush=True)

    print("  computing distances:", flush=True)
    D = compute_all_distances(
        Hs, args.methods, args.bins_1d, args.bins_2d, args.bins_3d
    )

    if args.save_matrices:
        C.save_distance_matrices(D, C.ensure_dir(seed_dir / "matrices"))

    res = C.evaluate_all(D, fam, linkage_method=args.linkage)
    res.insert(0, "rep_seed", seed)
    res.insert(0, "benchmark", benchmark)
    res.to_csv(tables / "results.csv", index=False)

    pd.DataFrame({"family": fam, "setting": sub, "size": size}).to_csv(
        tables / "labels.csv", index=False
    )
    C.save_json(
        {
            "benchmark": benchmark,
            "seed": seed,
            "N": args.N,
            "n_per_cell": args.n_per_cell,
            "bins_1d": args.bins_1d,
            "bins_2d": args.bins_2d,
            "bins_3d": args.bins_3d,
            "linkage": args.linkage,
            "methods": list(args.methods),
            "n_networks": len(Hs),
            "elapsed_seconds": time.time() - t_start,
        },
        seed_dir / "run_config.json",
    )

    fam_rows = res.set_index("method")
    print(
        f"  family-level AUPR/ARI (elapsed {time.time() - t_start:.0f}s):",
        flush=True,
    )
    for m in ["HyperEgo-hcp", "HPD", "HNS"]:
        if m in fam_rows.index:
            r = fam_rows.loc[m]
            print(
                f"    {m:<14} {r.AUPR:.4f} / {r.ARI:.4f}",
                flush=True,
            )
    return res


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--benchmark", default="all", choices=["parameters", "sizes", "resource", "all"]
    )
    ap.add_argument("--seeds", default=None, help="comma-separated, e.g. 123,223,323")
    ap.add_argument(
        "--n-seeds", type=int, default=20, help="if --seeds omitted, use 123,223,..."
    )
    ap.add_argument("--N", type=int, default=1000)
    ap.add_argument("--n-per-cell", type=int, default=5)
    ap.add_argument("--bins-1d", type=int, default=20)
    ap.add_argument("--bins-2d", type=int, default=15)
    ap.add_argument("--bins-3d", type=int, default=10)
    ap.add_argument("--linkage", default="average")
    ap.add_argument(
        "--methods",
        default="all",
        help="'all', 'hyperego', or a comma-separated list",
    )
    ap.add_argument("--save-matrices", action="store_true")
    ap.add_argument("--output-dir", default="outputs/synthetic")
    args = ap.parse_args()

    if args.seeds:
        seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    else:
        seeds = [123 + 100 * i for i in range(args.n_seeds)]

    if args.methods == "all":
        methods = list(C.ALL_METHODS)
    elif args.methods == "hyperego":
        methods = list(C.HYPEREGO_METHODS)
    else:
        methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    args.methods = methods

    benchmarks = (
        ["parameters", "sizes", "resource"]
        if args.benchmark == "all"
        else [args.benchmark]
    )

    out_root = C.ensure_dir(Path(args.output_dir))
    C.save_json(
        {
            "seeds": seeds,
            "benchmarks": benchmarks,
            "methods": methods,
            "N": args.N,
            "n_per_cell": args.n_per_cell,
            "bins": [args.bins_1d, args.bins_2d, args.bins_3d],
            "linkage": args.linkage,
            "started": C.now_string(),
        },
        out_root / "run_config.json",
    )

    print(
        f"benchmarks: {len(benchmarks)} benchmark(s) x {len(seeds)} seeds x {len(methods)} methods"
    )
    print(f"methods: {', '.join(methods)}")

    all_rows: List[pd.DataFrame] = []
    summary_dir = C.ensure_dir(out_root / "summary")
    for benchmark in benchmarks:
        for seed in seeds:
            res = run_one_seed(args, benchmark, seed, out_root)
            all_rows.append(res)

            pd.concat(all_rows, ignore_index=True).to_csv(
                summary_dir / "all_results_by_seed.csv", index=False
            )

    combined = pd.concat(all_rows, ignore_index=True)
    combined.to_csv(summary_dir / "all_results_by_seed.csv", index=False)
    print(
        f"\n[{C.now_string()}] benchmarks complete -> {summary_dir / 'all_results_by_seed.csv'}"
    )
    print(
        "Next: python aggregate_results.py --input "
        + str(summary_dir / "all_results_by_seed.csv")
    )


if __name__ == "__main__":
    main()
