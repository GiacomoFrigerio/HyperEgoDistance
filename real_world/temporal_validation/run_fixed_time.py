# Compare interaction snapshots over fixed physical-time intervals.
# Empty intervals keep their positions on the time grid.

from __future__ import annotations
import argparse
import gzip
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform

import numpy as np
import pandas as pd
import xgi
from scipy.spatial.distance import pdist, squareform
from scipy.stats import spearmanr

from hyperego import node_feature_table, cdf_3d

DATASETS = [
    "contact-primary-school",
    "contact-high-school",
    "hospital-lyon",
    "hypertext-conference",
    "sfhh-conference",
]
VERSION = "1.0"


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, default=str) + "\n")


def read_events(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def save_events(path, events):
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for e in events:
            f.write(json.dumps(e) + "\n")


def load_events(dataset, path, input_events=None):
    if input_events:
        events = read_events(input_events)
    elif path.exists():
        events = read_events(path)
    else:
        print(f"Loading {dataset} from XGI...", flush=True)
        H = xgi.load_xgi_data(dataset, cache=True)
        events = []
        for eid, nodes in H.edges.members(dtype=dict).items():
            ts = H.edges[eid].get("timestamp")
            if ts is None or len(nodes) < 2:
                continue

            if isinstance(ts, (int, float)) or str(ts).replace(".", "", 1).isdigit():
                raise ValueError(
                    "Numeric timestamp: specify its units and convert to ISO8601 first."
                )
            events.append(
                {
                    "edge_id": str(eid),
                    "timestamp": str(ts),
                    "nodes": sorted(str(u) for u in nodes),
                }
            )
    if not events:
        raise ValueError(f"{dataset}: no timestamped interaction events.")
    times = pd.to_datetime([e["timestamp"] for e in events], utc=True, format="mixed")
    order = np.argsort(times.as_unit("ns").asi8, kind="stable")
    events = [events[i] for i in order]
    for e in events:
        e["timestamp"] = pd.Timestamp(e["timestamp"]).isoformat()
        e["nodes"] = sorted(set(str(u) for u in e["nodes"]))
        if len(e["nodes"]) < 2:
            raise ValueError("Input events must contain at least two distinct nodes.")
    save_events(path, events)
    return events


def make_plan(events, scope, resolution_seconds, manual_minutes=None):
    times = (
        pd.to_datetime([e["timestamp"] for e in events], utc=True, format="mixed")
        .as_unit("ns")
        .asi8
    )
    n = len(times)

    if scope == "paper":
        if n < 18000:
            raise ValueError(
                "Paper scope needs 18,000 events. Use --scope full for a smaller dataset."
            )
        start_index = (n - 18000) // 2
        start = int(times[start_index])
        stop = int(times[start_index + 17999]) + resolution_seconds * 10**9
    else:
        start = int(times[0])
        stop = int(times[-1]) + resolution_seconds * 10**9
    span_seconds = (stop - start) / 1e9
    calibration_times = times[(times >= start) & (times < stop)]
    n_blocks = len(calibration_times) // 500
    calibration_median = None
    if manual_minutes is None:
        if n_blocks < 3:
            raise ValueError(
                "Automatic calibration needs at least 1,500 events; supply durations explicitly."
            )
        blocks = calibration_times[: n_blocks * 500].reshape(n_blocks, 500)
        widths = (blocks[:, -1] - blocks[:, 0]) / 1e9 + resolution_seconds
        calibration_median = float(np.median(widths))

        preferred = np.array(
            [
                40,
                80,
                120,
                240,
                360,
                600,
                1200,
                1800,
                2400,
                3600,
                5400,
                7200,
                10800,
                14400,
                21600,
                43200,
            ]
        )
        preferred = preferred[preferred % (2 * resolution_seconds) == 0]
        if len(preferred) == 0:
            raise ValueError("Use explicit durations for this measurement resolution.")
        base = int(preferred[np.argmin(np.abs(np.log(preferred / calibration_median)))])
        durations = [base // 2, base, base * 2]
        common_stop = start + int(span_seconds // (base * 2)) * (base * 2) * 10**9
        rule = "half/base/double median-duration calibration of 500-event blocks, rounded to readable clock durations"
    else:
        raw = np.array(manual_minutes, dtype=float) * 60
        if np.any(raw <= 0) or not np.allclose(
            raw / resolution_seconds, np.round(raw / resolution_seconds)
        ):
            raise ValueError(
                "Durations must be positive multiples of --resolution-seconds."
            )
        durations = sorted(set(int(round(v)) for v in raw))

        common_multiple = int(np.lcm.reduce(durations))
        common_stop = (
            start + int(span_seconds // common_multiple) * common_multiple * 10**9
        )
        rule = "user-specified durations; common interval trimmed to a multiple of all widths"
    if common_stop <= start or (common_stop - start) / 1e9 < 3 * max(durations):
        raise ValueError("Fewer than 3 coarse windows fit. Choose shorter durations.")
    selected = [e for e, t in zip(events, times) if start <= t < common_stop]
    plan = {
        "scope": scope,
        "start": pd.Timestamp(start, tz="UTC").isoformat(),
        "end_exclusive": pd.Timestamp(common_stop, tz="UTC").isoformat(),
        "candidate_end_exclusive": pd.Timestamp(stop, tz="UTC").isoformat(),
        "trailing_seconds_excluded": (stop - common_stop) / 1e9,
        "duration_seconds": durations,
        "duration_minutes": [s / 60 for s in durations],
        "n_slots": [int((common_stop - start) // (s * 10**9)) for s in durations],
        "selected_events": len(selected),
        "selection_rule": rule,
        "measurement_resolution_seconds": resolution_seconds,
        "calibration_median_500_event_seconds": calibration_median,
    }
    return plan, selected


def window_grid(events, plan, seconds, min_events=1, min_nodes=2):
    start = pd.Timestamp(plan["start"]).value
    stop = pd.Timestamp(plan["end_exclusive"]).value
    step = seconds * 10**9
    n = int((stop - start) // step)
    groups = [[] for _ in range(n)]
    for e in events:
        k = int((pd.Timestamp(e["timestamp"]).value - start) // step)
        if 0 <= k < n:
            groups[k].append(e)
    windows, rows = [], []
    for k, block in enumerate(groups):
        H = xgi.Hypergraph()
        for j, e in enumerate(block):
            H.add_edge(e["nodes"], idx=j)
        valid = len(block) >= min_events and len(H.nodes) >= min_nodes
        windows.append(H if valid else None)
        sizes = [len(e["nodes"]) for e in block]
        rows.append(
            {
                "slot": k,
                "timestamp_start": pd.Timestamp(start + k * step, tz="UTC").isoformat(),
                "timestamp_end_exclusive": pd.Timestamp(
                    start + (k + 1) * step, tz="UTC"
                ).isoformat(),
                "timestamp_midpoint": pd.Timestamp(
                    start + k * step + step // 2, tz="UTC"
                ).isoformat(),
                "n_events": len(block),
                "n_nodes": len(H.nodes),
                "n_unique_hyperedges": len({tuple(e["nodes"]) for e in block}),
                "mean_edge_size": float(np.mean(sizes)) if sizes else np.nan,
                "valid": valid,
                "reason": "" if valid else "empty_or_below_minimum",
            }
        )
    return windows, pd.DataFrame(rows)


def rho(x, y):
    if len(x) < 3 or np.ptp(y) == 0:
        return float("nan")
    return float(spearmanr(x, y).statistic)


def lag_analysis(D, seconds, max_lag, min_pairs, n_perm, seed):
    valid = np.flatnonzero(np.isfinite(np.diag(D)))
    valid_mask = np.isfinite(np.diag(D))
    plans = []
    for lag in range(1, min(max_lag, len(D) - 1) + 1):
        left = np.arange(len(D) - lag)
        left = left[valid_mask[left] & valid_mask[left + lag]]
        if len(left) >= min_pairs:
            plans.append((lag, left, left + lag))
    if not plans:
        raise ValueError(
            "No lag has enough valid pairs; shorten windows or lower --min-pairs."
        )
    lags = np.array([p[0] for p in plans])
    empirical = np.array([D[i, j].mean() for _, i, j in plans])
    null = np.empty((n_perm, len(plans)))
    rng = np.random.default_rng(seed)

    for r in range(n_perm):
        p = np.arange(len(D))
        p[valid] = rng.permutation(valid)
        null[r] = [D[p[i], p[j]].mean() for _, i, j in plans]
    null_mean = null.mean(axis=0)
    lo, hi = np.quantile(null, [0.025, 0.975], axis=0)
    memory = np.divide(
        empirical, null_mean, out=np.full_like(empirical, np.nan), where=null_mean > 0
    )
    curve = pd.DataFrame(
        {
            "lag_windows": lags,
            "tau_hours": lags * seconds / 3600,
            "n_pairs": [len(i) for _, i, _ in plans],
            "empirical_mean_distance": empirical,
            "null_mean_distance": null_mean,
            "null_q025": lo,
            "null_q975": hi,
            "structural_memory_excess": 1 - memory,
            "pointwise_p_lower": (1 + (null <= empirical).sum(axis=0)) / (n_perm + 1),
            "below_null_q025": empirical < lo,
        }
    )
    observed_rho = rho(lags, empirical)
    summary = {
        "rho_empirical": observed_rho,
        "n_lags": len(lags),
        "n_permutations": n_perm,
        "min_pairs": min_pairs,
        "max_lag_windows": max_lag,
    }
    return curve, summary, null


def analyze(events, plan, seconds, out, args, dataset):
    config = {
        "code_version": VERSION,
        "dataset": dataset,
        "plan": plan,
        "window_seconds": seconds,
        "bins": args.bins,
        "seed": args.seed,
        "n_permutations": args.n_permutations,
        "max_lag": args.max_lag,
        "min_pairs": args.min_pairs,
        "min_events": args.min_events,
        "min_nodes": args.min_nodes,
        "events_sha256": hashlib.sha256(
            json.dumps(events, sort_keys=True).encode()
        ).hexdigest(),
        "null": "permute eligible snapshots among eligible fixed clock positions, retaining empty/invalid slots",
        "distance": "Euclidean distance of HCP CDFs divided by sqrt(number of CDF cells)",
        "inference": "pointwise null quantiles; no multiple-testing correction",
    }
    key = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    marker = out / "COMPLETE.json"
    if marker.exists():
        if json.loads(marker.read_text())["config_sha256"] != key:
            raise ValueError(
                f"{out} has different completed settings; choose another --output-root."
            )
        print(f"Reusing completed run: {out}", flush=True)
        return
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "run_config.json", config)
    windows, meta = window_grid(events, plan, seconds, args.min_events, args.min_nodes)
    meta.to_csv(out / "windows.csv", index=False)
    valid = np.flatnonzero(meta.valid.to_numpy())
    if len(valid) < 3:
        raise ValueError(f"{out}: fewer than 3 valid windows.")
    features, signatures = [], []
    for count, k in enumerate(valid, 1):
        print(
            f"{dataset} {seconds/60:g} min: HCP {count}/{len(valid)} ({len(windows[k].edges)} events)",
            flush=True,
        )
        f = node_feature_table(windows[k])
        signatures.append(
            cdf_3d(f.h.to_numpy(), f.c.to_numpy(), f.p.to_numpy(), bins=args.bins)
        )
        f.insert(0, "slot", int(k))
        features.append(f)
    pd.concat(features, ignore_index=True).to_csv(
        out / "node_features.csv.gz", index=False, compression="gzip"
    )
    S = np.stack(signatures)
    np.savez_compressed(
        out / "signatures_hcp.npz", signatures=S, slots=valid, bins=args.bins
    )
    D = np.full((len(windows), len(windows)), np.nan)
    D[np.ix_(valid, valid)] = squareform(
        pdist(S.reshape(len(S), -1), "euclidean")
    ) / np.sqrt(args.bins**3)
    np.save(out / "distance_hcp.npy", D)
    pd.DataFrame(D, index=meta.slot, columns=meta.slot).to_csv(
        out / "distance_hcp.csv", index_label="slot"
    )
    i, j = np.triu_indices(len(D), 1)
    keep = np.isfinite(D[i, j])
    i, j = i[keep], j[keep]
    pd.DataFrame(
        {
            "slot_i": i,
            "slot_j": j,
            "lag_windows": j - i,
            "tau_hours": (j - i) * seconds / 3600,
            "distance_hcp": D[i, j],
            "n_events_i": meta.n_events.to_numpy()[i],
            "n_events_j": meta.n_events.to_numpy()[j],
            "n_nodes_i": meta.n_nodes.to_numpy()[i],
            "n_nodes_j": meta.n_nodes.to_numpy()[j],
        }
    ).to_csv(out / "pairwise_distances.csv.gz", index=False, compression="gzip")
    max_lag = args.max_lag if args.max_lag else max(1, len(D) // 3)
    curve, summary, null = lag_analysis(
        D, seconds, max_lag, args.min_pairs, args.n_permutations, args.seed
    )
    curve.to_csv(out / "memory_curves.csv", index=False)
    np.savez_compressed(
        out / "permutation_null.npz",
        mean_distances=null,
        lag_windows=curve.lag_windows.to_numpy(),
    )
    summary.update(
        dataset=dataset,
        window_minutes=seconds / 60,
        n_slots=len(D),
        n_valid=len(valid),
        n_invalid=len(D) - len(valid),
        n_events=int(meta.n_events.sum()),
        median_events=float(meta.n_events.median()),
        min_events=int(meta.n_events.min()),
        max_events=int(meta.n_events.max()),
    )
    pd.DataFrame([summary]).to_csv(out / "summary.csv", index=False)
    write_json(marker, {"config_sha256": key})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--datasets", nargs="+", default=DATASETS)
    p.add_argument(
        "--output-root", type=Path, default=Path("RealWorld_results/fixed_time")
    )
    p.add_argument("--scope", choices=["paper", "full"], default="paper")
    p.add_argument(
        "--durations-minutes",
        type=float,
        nargs="+",
        help="Apply these explicit durations to selected datasets.",
    )
    p.add_argument("--resolution-seconds", type=int, default=20)
    p.add_argument("--plan-only", action="store_true")
    p.add_argument(
        "--input-events",
        type=Path,
        help="Offline .jsonl.gz with timestamp, edge_id, nodes; one dataset only.",
    )
    p.add_argument("--bins", type=int, default=10)
    p.add_argument("--n-permutations", type=int, default=10000)
    p.add_argument("--seed", type=int, default=1729)
    p.add_argument(
        "--max-lag",
        type=int,
        default=0,
        help="0: approximately one third of the selected physical-time span.",
    )
    p.add_argument("--min-pairs", type=int, default=5)
    p.add_argument("--min-events", type=int, default=1)
    p.add_argument("--min-nodes", type=int, default=2)
    args = p.parse_args()
    if args.input_events and len(args.datasets) != 1:
        p.error("--input-events needs exactly one dataset name")
    if (
        min(
            args.resolution_seconds,
            args.bins,
            args.n_permutations,
            args.min_pairs,
            args.min_events,
            args.min_nodes,
        )
        < 1
        or args.max_lag < 0
    ):
        p.error("Counts must be positive and --max-lag non-negative.")
    args.output_root.mkdir(parents=True, exist_ok=True)
    versions = {"python": platform.python_version(), "pipeline_version": VERSION}
    for name in ["numpy", "pandas", "scipy", "xgi"]:
        versions[name] = importlib.metadata.version(name)
    write_json(args.output_root / "environment.json", versions)
    for dataset in args.datasets:
        if Path(dataset).name != dataset or dataset in {".", ".."}:
            p.error("Dataset names must be simple directory names.")
        root = args.output_root / dataset
        root.mkdir(parents=True, exist_ok=True)
        events = load_events(
            dataset, root / "source_events.jsonl.gz", args.input_events
        )
        plan, selected = make_plan(
            events, args.scope, args.resolution_seconds, args.durations_minutes
        )
        diagnostics = []
        for seconds in plan["duration_seconds"]:
            _, wm = window_grid(
                selected, plan, seconds, args.min_events, args.min_nodes
            )
            valid = wm.valid.to_numpy()
            limit = args.max_lag or max(1, len(wm) // 3)
            eligible_lags = sum(
                int(np.sum(valid[:-lag] & valid[lag:])) >= args.min_pairs
                for lag in range(1, min(limit, len(wm) - 1) + 1)
            )
            occupied_counts = wm.loc[wm.valid, "n_events"]
            diagnostics.append(
                {
                    "window_minutes": seconds / 60,
                    "n_slots": len(wm),
                    "n_valid": int(valid.sum()),
                    "n_empty_or_invalid": int((~valid).sum()),
                    "median_events_valid": (
                        float(occupied_counts.median())
                        if len(occupied_counts)
                        else None
                    ),
                    "max_events": int(wm.n_events.max()),
                    "eligible_lags": eligible_lags,
                }
            )
        plan["diagnostics"] = diagnostics

        plan_path = root / "window_plan.json"
        if plan_path.exists() and json.loads(plan_path.read_text()) != plan:
            raise ValueError(f"{root}: window plan differs; use a new --output-root.")
        write_json(plan_path, plan)
        save_events(root / "selected_events.jsonl.gz", selected)
        print(
            f"{dataset}: minutes={plan['duration_minutes']}; slots={plan['n_slots']}; events={len(selected)}",
            flush=True,
        )
        for d in diagnostics:
            print("  " + json.dumps(d), flush=True)
        if args.plan_only:
            continue
        for seconds in plan["duration_seconds"]:
            analyze(selected, plan, seconds, root / f"window_{seconds}s", args, dataset)


if __name__ == "__main__":
    main()
