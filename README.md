# HyperEgo

HyperEgo compares hypergraphs through distributions of local egonet features. Node labels need not match across hypergraphs. The public API in `hyperego.py` provides node features, CDF signatures and distances. The rest of the repository reproduces the analyses of the paper *Higher-order egonet signatures enable effective alignment-free hypergraph comparison*.

## Installation

The tested environment uses Python 3.12. Run the following commands at the repository root. On Windows, activate the environment with `.venv\Scripts\Activate.ps1`.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-tested.txt
```

The version ranges in `requirements.txt` are an alternative for other environments. The reference implementation of HNS and HPD and its license are in `Hor_dissimilarity_measures`.

## Reproduce the tables and figures

The following commands work offline after installation. All write to `outputs/paper`.

```bash
python -m analysis.report
python -m figures.figure3
python projection_figure.py
python -m figures.figure5
```

| Command | Output |
| --- | --- |
| `analysis.report` | Six-family column of Table 1, all of Table 2, per-seed scores, and the paired difference between WEgo-sp and HEgo-hcp with its 95% interval. |
| `figures.figure3` | Figure 3. The ER, CM and WS rows are supplied as a file. The six-family row is drawn from the same 20 seeds as the tables. |
| `projection_figure.py` | Figure 4, from the saved results in `data/switch`. |
| `figures.figure5` | Figure 5, from the saved lag curves. |

Figures 1, 2 and 6 are schematic drawings and are not generated here. The raw contact data are available from their providers.

## Six-family benchmark

```bash
python -m analysis.six_family --workers 4
python -m analysis.report --runs outputs/table2 --out outputs/recomputed
python -m figures.figure3 --runs outputs/table2 --out outputs/recomputed/fig3_benchmark-full.pdf
```

The first command generates 90 hypergraphs for each of the 20 seeds in `configs/seeds.json` and computes all HEgo, WEgo and ProjEgo scores on those graphs. Use `--seeds 123` to run a single seed. The report requires all 20.

By default the report and Figure 3 read the saved HPD and HNS distances. To recompute them, which is the slowest step, run

```bash
for seed in $(seq 123 100 2023); do
  python extension_v4_production/run_A.py \
    --config extension_v4_production/config/prod_A.json \
    --seed "$seed" --outdir outputs/six_family
done
```

and pass `--references outputs/six_family` to both commands. Each seed is independent and can be a separate cluster job. `config/smoke_A.json` is a small configuration for a quick test.

## ER, CM and WS benchmarks

```bash
python ComparingHOs_multiseed.py \
  --benchmark all --n-seeds 20 --N 1000 --n-per-cell 5 \
  --methods all --save-matrices --output-dir outputs/synthetic

python aggregate_results.py \
  --input outputs/synthetic/summary/all_results_by_seed.csv
```

This computes the matched-resource, size-variation and parameter-variation columns of Table 1. The size benchmark uses `N = 1000, 1500, 2000`; `--N` controls the other two. The parameter values are defined near the top of `ComparingHOs_multiseed.py`. For a quick test:

```bash
python ComparingHOs_multiseed.py \
  --benchmark parameters --N 60 --n-per-cell 2 --seeds 123 \
  --methods HyperEgo-hcp,HPD,HNS --save-matrices \
  --output-dir outputs/smoke_synthetic

python figures/plot_benchmark.py \
  --results outputs/smoke_synthetic/parameters/seed_123/tables/results.csv \
  --run-dir outputs/smoke_synthetic/parameters/seed_123 \
  --output outputs/parameter_benchmark.pdf
```

`python -m analysis.matched_profiles` counts the hyperedges of each size in every matched-resource hypergraph.

## Projection-preserving group switch

```bash
python projection_figure.py --recompute
```

The seed is 913117, with 30 backgrounds at each of 0, 20 and 60 extra hyperedges, six hypergraphs per regime and 20 modules per hypergraph. The 19 tree links use node 7 of every module. Each extra hyperedge joins two or three distinct modules and takes one node, drawn uniformly from nodes 1 to 7, in each. Duplicate hyperedges are redrawn. The code checks after every switch that the pair counts at each hyperedge size are unchanged. The 95% intervals use 1,000 background resamples. There are 62,640 cross-background pairs per level.

## SocioPatterns interaction snapshots

The fixed-time pipeline is under `real_world/temporal_validation`. Run package modules with `python -m` from the repository root.

```bash
python -m real_world.temporal_validation.run_fixed_time \
  --datasets contact-primary-school --plan-only \
  --output-root RealWorld_results/fixed_time

python -m real_world.temporal_validation.run_fixed_time \
  --datasets contact-primary-school \
  --output-root RealWorld_results/fixed_time
```

The default datasets are the five SocioPatterns systems. This pipeline reads timestamped hyperedges distributed through XGI; it does not reconstruct contact groups from raw pairwise sensor records. It retains repeated group-event records within snapshots and preserves missing clock intervals. The default analysis selects a central interval based on 18,000 events and calibrates three physical window durations. The selected interval is shared by the three durations. `--scope full` uses the full recording; use a fresh output root when changing settings. The window plans used in the paper are stored under `configs/fixed_time_plans` for comparison; the runner computes its own plan.

For offline inputs use `--input-events path/to/events.jsonl.gz` and exactly one dataset name. Each JSON line must contain `timestamp` in ISO 8601 form, `edge_id`, and a list of `nodes`. Use `--scope full --durations-minutes ...` for a short recording. See `--help` for eligibility, lag, grid, and permutation settings. Raw data downloads require network access.

The paper uses 10 bins per coordinate, 10,000 permutations and seed 1729. The lag limit is one third of the number of clock slots, rounded down, and at least five eligible pairs are required. For all five datasets, omit `--datasets contact-primary-school` and then run `python -m figures.figure5 --input-root RealWorld_results/fixed_time`.

## Settings and numerical conventions

Scores depend on the number of bins. Use the settings below to reproduce the paper.

| Analysis | Bins per coordinate | Distance normalization for K cells |
| --- | --- | --- |
| ER, CM and WS benchmarks | 20, 15, 10 for one, two, three features | `sqrt(K)` |
| Six-family HEgo and WEgo | 20 | `sqrt(K - 1)` |
| Six-family ProjEgo-dcp | 10 | `sqrt(K - 1)` |
| Group switch | 20 | `sqrt(K - 1)` |
| SocioPatterns HEgo-hcp | 10 | `sqrt(K)` |

The last cell is constant for nonempty hypergraphs, so the two normalizations differ by a common factor within a method and give the same AUPR and ARI. In the rows with `sqrt(K - 1)`, a coordinate within 64 double-precision machine epsilons of a bin edge is assigned to that edge.

`analysis_core.py` implements the weighted projections. Size weights contribute 1/|e| to each pair in e and count weights contribute 1. A retained loop contributes once to the strength. The persistence numerator sums the weights inside the closed egonet and the denominator sums the strengths of its nodes. Weighted clustering uses the off-diagonal weights. With size weights and loops, strength and persistence equal the HEgo h and p coordinates.

AUPR denotes average precision. Family comparisons use negative distance as the score, with same-family pairs positive. The switch experiment uses positive distance, with different-regime pairs positive. ARI uses average-linkage clustering with the true number of classes. HNS uses the Canberra distance divided by the signature length. Standard deviations use 19 degrees of freedom. The paired interval uses 1,000,000 bootstrap resamples of the 20 seeds.

## Compare two hypergraphs

```python
import xgi
from hyperego import node_feature_table, hyper_ego_signature, signature_distance

first = xgi.Hypergraph([[0, 1, 2], [1, 2, 3], [3, 4]])
second = xgi.Hypergraph([[0, 1, 2], [2, 3, 4], [0, 4]])

features = node_feature_table(first)
sig_first = hyper_ego_signature(first, mode="hcp")
sig_second = hyper_ego_signature(second, mode="hcp")
distance = signature_distance(sig_first, sig_second)
print(distance)
```

Run the complete example with:

```bash
python -m examples.compare
```

It saves the node-feature tables and signatures under `outputs/example`. The example distance is approximately `0.06292853`.

For several hypergraphs, compute each signature once and reuse it for all pairwise distances:

```python
import numpy as np

hypergraphs = [first, second]
signatures = [hyper_ego_signature(H, mode="hcp") for H in hypergraphs]
D = np.zeros((len(signatures), len(signatures)))
for i in range(len(signatures)):
    for j in range(i + 1, len(signatures)):
        D[i, j] = D[j, i] = signature_distance(signatures[i], signatures[j])
```

### Features and conventions

`node_feature_table(H)` returns one row per node and the columns `node`, `h`, `c`, and `p`.

| Coordinate | Definition |
| --- | --- |
| `h` | Hyperdegree divided by the largest hyperdegree in the same hypergraph |
| `c` | Zhou–Nakhleh local hypergraph clustering coefficient |
| `p` | Probability that a stationary walker, conditioned on starting in the closed egonet, remains there after one step |

The walk selects an incident hyperedge uniformly, then selects a node of that hyperedge uniformly, including the current node. For the closed egonet `S`, persistence is `sum_e |e ∩ S|² / |e|`, divided by `sum_{v ∈ S} d_v`.

The implementation ignores hyperedges of size less than two when computing these features. Explicit isolated nodes remain in the feature table, with `h = c = p = 0`, and enter the signature. An empty hypergraph gives a zero signature. Duplicate edge records retained by the input XGI hypergraph count separately; the method does not merge them. Node labels within each hypergraph must be sortable, for example all integers or all strings.

### Signatures and distances

The available modes are `h`, `c`, `p`, `hc`, `hp`, `cp`, and `hcp`. Each signature is an empirical cumulative distribution on a regular grid in `[0, 1]`.

| Dimension | Default bins | Signature shape |
| --- | --- | --- |
| One | `bins_1d=20` | `(20,)` |
| Two | `bins_2d=15` | `(15, 15)` |
| Three | `bins_3d=10` | `(10, 10, 10)` |

Compare signatures made with the same mode and grid. The default distance is the Euclidean distance between flattened CDFs divided by the square root of the number of grid points. `metric="l1"` uses the mean absolute difference; `normalize=False` returns the unscaled norm.

```python
sig_first = hyper_ego_signature(first, mode="hcp", bins_3d=20)
sig_second = hyper_ego_signature(second, mode="hcp", bins_3d=20)
distance = signature_distance(sig_first, sig_second, metric="l2")
```

## Generate synthetic families

### ER, configuration, and small-world families

`ComparingHOs_common.py` contains the layered ER, configuration-model, and rewired-ring generators used by the parameter and size benchmarks. The ER helper `scaled_er_ps` converts target layer degrees into sampling probabilities. The configuration-model generator draws layer degree sequences; the small-world generator rewires ring-based layers. They use the supplied reference implementation and XGI.

```python
from ComparingHOs_common import generate_er_family, generate_cm_family, generate_ws_family, scaled_er_ps

ER = generate_er_family(5, 1000, scaled_er_ps(1000, (4.0, 2.0, 1.0)), seed=123)
CM = generate_cm_family(5, 1000, (4.0, 2.4, 1.4), seed=123)
WS = generate_ws_family(5, 1000, (0.04, 0.12, 0.22), seed=123)
```

For exact order-specific edge counts, use `matched_generators.py`:

```python
from matched_generators import generate_er_exact, generate_cm_exact, generate_ws_exact

counts = {2: 2000, 3: 800, 4: 350}
ER = generate_er_exact(N=1000, m_by_size=counts, seed=123)
CM = generate_cm_exact(N=1000, m_by_size=counts, seed=123, gamma=2.7)
WS = generate_ws_exact(N=1000, m_by_size=counts, rewiring_by_size=(0.2, 0.2, 0.2), seed=123)
```

The exact-resource CM sampler creates heterogeneous degrees using a fitness distribution and grouped stubs, with weighted filling of rejected edges. It does not preserve a prescribed degree sequence exactly. The exact-resource WS sampler rewires local candidates and fills any remaining edge deficit. These samplers preserve the requested number of distinct hyperedges of each size; they do not force every node to be active. Choose feasible counts for the node count.

### Six-family benchmark

The six-family generators are in `extension_v4_production/hoext/generators.py`.

| Family | Construction | Parameter levels |
| --- | --- | --- |
| RHG | Independently sampled hyperedges with variable weight dispersion | `sigma = 0, 0.15, 0.30` |
| CL | Weighted sampling with power-law node weights | `gamma = 2.1, 2.5, 3.0` |
| HSBM | Group-biased hyperedges in five blocks | `p_within = 0.4, 0.6, 0.8` |
| HWS | Rewired local higher-order interactions | `p_rewire = 0.02, 0.05, 0.10` |
| FLAG | Clique-derived candidate hyperedges from a geometric graph | `dim = 2, 3, 5` |
| AFF | Hyperedges biased by overlapping affiliation groups | `alpha = 0, 0.5, 1` |

FLAG enumerates candidate subsets of maximal cliques. The sampler stops if there are too few candidates of a given size. The resulting hypergraph need not be a full flag complex.

```python
from extension_v4_production.hoext.generators import build_corpus

corpus = build_corpus(
    seed=123, n=1000, m=2000, n_real=5,
    families=["RHG", "CL", "HSBM", "HWS", "FLAG", "AFF"],
    profile={2: 0.50, 3: 0.30, 4: 0.15, 5: 0.05},
    level_mode="all",
)
H = corpus[0].to_xgi()
```

`level_mode="all"` uses three levels per family; with five realizations per level this produces 90 hypergraphs per seed. `level_mode="central"` uses the middle level only. At `M=2000`, the size profile above gives exactly `(m2, m3, m4, m5) = (1000, 600, 300, 100)`. Smaller totals can require rounding. Isolated nodes are retained.

To generate and export small examples of all nine family labels:

```bash
python -m examples.generate_families
```

The edge lists and actual resource counts are written under `outputs/families`.

## Checks

```bash
python -m unittest discover -s tests -v
python tools/verify_manifest.py
```

The tests check the walk, projection weights, bin assignments, benchmark settings, saved inputs, temporal gaps and the group-switch invariants. The second command checks the files against the hashes in `source_manifest.json`; after an intentional change, refresh them with `python tools/update_manifest.py`. Generated outputs belong under `outputs/` or `RealWorld_results/`.

## License and attribution

The project is released under the MIT license (`LICENSE`). The reference implementation under `Hor_dissimilarity_measures` is by Cosimo Agostinelli and retains its own MIT license. Cite the HyperEgo paper when using this method, and credit the original methods and data sources when using the benchmark or the contact data.
