# Check the numerical conventions and the archived inputs behind the main comparisons.

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from analysis.report import DATA, SEEDS, check_scores, load_results, paired
from analysis.six_family import node_tables
from analysis_core import PROJECTIONS, cdf_counts, cdf_matrix, projection, weighted_features
from control_core import graph_features, exact_projection_equal
from extension_v4_production.hoext import adapters
from extension_v4_production.hoext.hgraph import HG
from hyperego import node_feature_table
from projection_figure import simulate_exact_separation
from recover import graph, make_background, pair_counts_by_size


class ProjectionTests(unittest.TestCase):
    def setUp(self):
        self.hg = HG(7, [(0, 1, 2), (0, 2), (2, 3, 4, 5), (1, 3), (0, 1, 4)])
        self.g = self.hg.to_dict()

    def test_dense_reference_all_four_rules(self):
        for rule in PROJECTIONS:
            with self.subTest(rule=rule):
                matrix, scale = projection(self.g, rule)
                actual, strengths = weighted_features(matrix, scale)
                W = np.zeros((7, 7))
                for edge in self.hg.edges:
                    W[np.ix_(edge, edge)] += 1 / len(edge) if rule.startswith("size") else 1
                if rule.endswith("noloop"):
                    np.fill_diagonal(W, 0)
                np.testing.assert_allclose(matrix.toarray() / scale, W)
                np.testing.assert_allclose(strengths, W.sum(axis=1))
                np.testing.assert_allclose(actual[:, 0], strengths / strengths.max())
                for i in range(7):
                    nodes = np.union1d([i], np.flatnonzero(W[i]))
                    volume = W[nodes].sum()
                    target = W[np.ix_(nodes, nodes)].sum() / volume if volume else 0
                    self.assertAlmostEqual(actual[i, 2], target)
                np.testing.assert_array_equal(actual[-1], [0, 0, 0])

    def test_xgi_matches_independent_projection(self):
        table = node_feature_table(self.hg.to_xgi())[["h", "c", "p"]].to_numpy()
        fast = node_tables(self.hg)
        np.testing.assert_allclose(table, fast["HEgo-hcp"], atol=1e-14)
        np.testing.assert_allclose(table[:, [0, 2]], fast["WEgo-size_loop-sp"], atol=1e-14)
        self.assertFalse(np.allclose(table[:, 1], fast["WEgo-size_loop-scp"][:, 1]))

    def test_adapter_counts_and_scaling(self):
        second = HG(7, [(0, 2, 5), (0, 3), (1, 4, 6)])
        for mode in ("h", "c", "p", "hc", "hp", "cp", "hcp"):
            method = adapters.load_methods(variants=[mode], include_hpd=False,
                                           include_hns=False)[0]
            a, b = [method.signature(h) for h in (self.hg, second)]
            self.assertEqual(len(a), 20 ** len(mode))
            self.assertEqual(a[-1], 7)
            expected = cdf_counts(node_tables(self.hg)["HEgo-" + mode], 20)[0]
            np.testing.assert_array_equal(a, expected)
            self.assertEqual(method.distance(a, b), cdf_matrix([a, b], [7, 7])[0][0, 1])

    def test_rounding_at_boundary(self):
        a = np.array([0, np.nextafter(.5, 0), .5, 1])[:, None]
        _, counts = cdf_counts(a, 20)
        self.assertEqual(counts[10], 2)
        self.assertEqual(counts[19], 1)
        self.assertEqual(counts[0], 1)
        self.assertEqual(cdf_counts(a, 20, stable=False)[1][9], 1)

    def test_switch_and_background(self):
        tree = make_background(np.random.default_rng(42), 0)
        edges = make_background(np.random.default_rng(42), 60)
        self.assertEqual(len(tree), 19)
        self.assertEqual(len(edges - tree), 60)
        self.assertTrue(all(u % 7 == 6 for edge in tree for u in edge))
        self.assertEqual({u % 7 for edge in edges - tree for u in edge}, set(range(7)))
        self.assertTrue(all(len({u // 7 for u in e}) == len(e) for e in edges))
        g, h = graph(edges, set()), graph(edges, {0, 8, 15})
        self.assertEqual(pair_counts_by_size(g), pair_counts_by_size(h))
        exact_projection_equal(graph_features(g)[3], graph_features(h)[3])

    def test_hub(self):
        with tempfile.TemporaryDirectory() as d:
            rows = simulate_exact_separation(Path(d))
        self.assertEqual(len(rows), 13)
        for method in ("WEgo", "HEgo-hp", "HNS", "HPD"):
            self.assertTrue(all(r[method] == 0 for r in rows))
        np.testing.assert_allclose([r["HEgo-hcp"] for r in rows], np.linspace(0, .2395993907025342, 13))


class PaperInputs(unittest.TestCase):
    def test_tables_and_paired_seeds(self):
        scores, _ = load_results()
        table = scores.pivot(index="seed", columns="method", values="AUPR")
        self.assertEqual(len(table), 20)
        self.assertAlmostEqual(table["HEgo-hcp"].mean(), .7522, places=4)
        self.assertAlmostEqual(table["WEgo-size_noloop-sp"].mean(), .7544, places=4)
        self.assertAlmostEqual(table["HNS"].mean(), .6976, places=4)
        self.assertAlmostEqual(table["HPD"].mean(), .5165, places=4)
        contrast = paired(table, "WEgo-size_noloop-sp", "HEgo-hcp", draws=100000)
        np.testing.assert_allclose([contrast[k] for k in ("mean_delta", "low95", "high95")],
                                   [.0022, -.0024, .0071], atol=1e-4)

    def test_missing_or_wrong_bins(self):
        scores = pd.read_csv(DATA / "six_family_scores.csv")
        with self.assertRaises(ValueError):
            check_scores(scores.iloc[1:])
        scores.loc[0, "bins"] = 15
        with self.assertRaises(ValueError):
            check_scores(scores)

    def test_profiles(self):
        for filename, n, counts in [("matched_profiles.csv", 15, [2000, 800, 350]),
                                     ("six_family_profiles.csv", 90, [1000, 600, 300, 100])]:
            frame = pd.read_csv(DATA / filename)
            self.assertEqual(frame.groupby("seed").size().to_dict(), dict.fromkeys(SEEDS, n))
            self.assertFalse(frame.duplicated(["seed", "index"]).any())
            self.assertTrue((frame.m == sum(counts)).all())
            self.assertTrue((frame.n == 1000).all())
            for k, expected in enumerate(counts, 2):
                self.assertTrue((frame[f"m{k}"] == expected).all())

    def test_background_results(self):
        results = pd.read_csv(DATA / "switch/recovery.csv")
        across = results[results.task == "across_backgrounds"]
        self.assertTrue((across.n_pairs == 62640).all())
        scores = across.pivot(index="extra_groups", columns="method", values="AUPR")
        np.testing.assert_allclose(scores["HEgo-hcp"], [.985, .916, .628], atol=.0005)
        np.testing.assert_allclose(scores[["Binary", "WEgo-size", "WEgo-count", "HNS", "HEgo-hp"]], .5)
        np.testing.assert_allclose(scores["HPD"], .5, atol=.0005)

    def test_temporal_inputs(self):
        curves = pd.read_csv(DATA / "fixed_time_curves.csv")
        self.assertEqual(curves.groupby(["dataset", "window_minutes"]).ngroups, 15)
        self.assertTrue((curves.bins == 10).all() and (curves.permutations == 10000).all())
        self.assertTrue((curves.seed == 1729).all() and (curves.n_pairs >= 5).all())
        for name, group in curves.groupby("dataset"):
            plan = json.loads((DATA.parent / "configs/fixed_time_plans" / (name + ".json")).read_text())
            self.assertEqual(sorted(group.window_minutes.unique()), plan["duration_minutes"])
        np.testing.assert_allclose(curves.structural_memory_excess,
                                   1 - curves.empirical_mean_distance / curves.null_mean_distance, atol=1e-13)


if __name__ == "__main__":
    unittest.main()
