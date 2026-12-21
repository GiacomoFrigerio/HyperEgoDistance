# Check the HyperEgo coordinates against their definitions on small hypergraphs.
# Include relabelling, isolates, repeated hyperedges, and an explicit random walk.

import unittest
import numpy as np
import xgi
from hyperego import node_feature_table, hyper_ego_signature, signature_distance


class HyperEgoTests(unittest.TestCase):
    def test_persistence_matches_explicit_transition_matrix(self):
        graph = xgi.Hypergraph([[0, 1, 2], [1, 2, 3], [3, 4], [0, 1, 2]])
        nodes = list(graph.nodes)
        edges = [set(e) for e in graph.edges.members()]
        degree = np.array([sum(v in e for e in edges) for v in nodes], dtype=float)
        transition = np.array(
            [
                [
                    sum(1 / len(e) for e in edges if u in e and v in e) / degree[i]
                    for v in nodes
                ]
                for i, u in enumerate(nodes)
            ]
        )
        features = node_feature_table(graph).set_index("node")
        for i, u in enumerate(nodes):
            egonet = set().union(*(e for e in edges if u in e))
            ix = [j for j, v in enumerate(nodes) if v in egonet]
            weights = degree[ix] / degree[ix].sum()
            persistence = weights @ transition[np.ix_(ix, ix)].sum(axis=1)
            self.assertAlmostEqual(features.loc[u, "p"], persistence)

    def test_isolates_and_repeated_edges(self):
        graph = xgi.Hypergraph([[0, 1], [0, 1], [1, 2]])
        graph.add_node(3)
        features = node_feature_table(graph).set_index("node")
        np.testing.assert_array_equal(features.loc[3, ["h", "c", "p"]], [0, 0, 0])
        self.assertAlmostEqual(features.loc[0, "h"], 2 / 3)
        self.assertEqual(features.loc[1, "h"], 1)

    def test_node_labels_do_not_change_signatures(self):
        edges = [[0, 1, 2], [2, 3], [1, 4]]
        graph = xgi.Hypergraph(edges)
        renamed = xgi.Hypergraph([[f"person-{v}" for v in e] for e in edges])
        for mode in ["h", "c", "p", "hc", "hp", "cp", "hcp"]:
            np.testing.assert_allclose(
                hyper_ego_signature(graph, mode), hyper_ego_signature(renamed, mode)
            )

    def test_normalized_distance(self):
        a = np.array([0.0, 0.2, 0.4, 1.0])
        b = np.array([0.0, 0.4, 0.6, 1.0])
        self.assertAlmostEqual(signature_distance(a, b), np.sqrt(np.mean((a - b) ** 2)))
        self.assertAlmostEqual(
            signature_distance(a, b, metric="l1"), np.mean(np.abs(a - b))
        )
        self.assertEqual(signature_distance(a, a), 0)


if __name__ == "__main__":
    unittest.main()
