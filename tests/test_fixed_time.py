# Check time boundaries, repeated events, missing intervals, and distance calculations.

import unittest
import numpy as np
import pandas as pd
import xgi
from real_world.temporal_validation.run_fixed_time import (
    window_grid,
    lag_analysis,
    make_plan,
)
from hyperego import (
    node_feature_table,
    cdf_3d,
    signature_distance,
)


class FixedTimeTests(unittest.TestCase):
    def test_boundaries_duplicates_and_gaps(self):
        start = pd.Timestamp("2020-01-01T00:00:00Z")
        events = [
            {
                "timestamp": (start + pd.Timedelta(seconds=t)).isoformat(),
                "edge_id": str(k),
                "nodes": ["a", "b"],
            }
            for k, t in enumerate([0, 59, 60, 60, 180, 239, 240])
        ]
        plan = {
            "start": start.isoformat(),
            "end_exclusive": (start + pd.Timedelta(seconds=240)).isoformat(),
        }
        windows, meta = window_grid(events, plan, 60)
        self.assertEqual(meta.n_events.tolist(), [2, 2, 0, 2])
        self.assertEqual(meta.valid.tolist(), [True, True, False, True])
        self.assertIsNone(windows[2])
        self.assertEqual(len(windows[1].edges), 2)
        self.assertEqual(meta.n_unique_hyperedges.tolist(), [1, 1, 0, 1])

    def test_gap_is_not_compressed(self):
        D = np.array(
            [
                [0, 0.2, np.nan, 0.8],
                [0.2, 0, np.nan, 0.4],
                [np.nan] * 4,
                [0.8, 0.4, np.nan, 0],
            ]
        )
        curve, summary, null = lag_analysis(D, 60, 3, 1, 30, 12)
        np.testing.assert_allclose(curve.empirical_mean_distance, [0.2, 0.4, 0.8])
        np.testing.assert_allclose(curve.tau_hours, [1 / 60, 2 / 60, 3 / 60])
        self.assertEqual(null.shape, (30, 3))
        self.assertTrue(np.all(np.isfinite(null)))
        _, _, again = lag_analysis(D, 60, 3, 1, 30, 12)
        np.testing.assert_array_equal(null, again)

    def test_same_interval_all_scales(self):
        start = pd.Timestamp("2020-01-01T00:00:00Z")
        events = [
            {
                "timestamp": (start + pd.Timedelta(seconds=t)).isoformat(),
                "edge_id": str(t),
                "nodes": ["a", "b"],
            }
            for t in range(0, 360000, 20)
        ]
        plan, chosen = make_plan(events, "full", 20)
        for seconds in plan["duration_seconds"]:
            _, m = window_grid(chosen, plan, seconds)
            self.assertEqual(int(m.n_events.sum()), len(chosen))
            self.assertEqual(m.iloc[0].timestamp_start, plan["start"])
            self.assertEqual(m.iloc[-1].timestamp_end_exclusive, plan["end_exclusive"])

    def test_feature_and_distance_known_case(self):
        H = xgi.Hypergraph()
        H.add_edge(["a", "b", "c"], idx=0)
        f = node_feature_table(H)
        np.testing.assert_allclose(f.h, 1)
        np.testing.assert_allclose(f.c, 0)
        np.testing.assert_allclose(f.p, 1)
        sig = cdf_3d(f.h.to_numpy(), f.c.to_numpy(), f.p.to_numpy(), bins=10)
        self.assertEqual(signature_distance(sig, sig), 0)
        other = np.zeros_like(sig)
        self.assertAlmostEqual(
            signature_distance(sig, other), np.linalg.norm(sig.ravel()) / np.sqrt(1000)
        )


if __name__ == "__main__":
    unittest.main()
