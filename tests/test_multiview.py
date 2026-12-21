import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from rankwalk import fit_rankwalk, train_gnn


class MultiViewTests(unittest.TestCase):
    def setUp(self):
        self.data = pd.DataFrame(
            [(f"p{i}", t, m, 10*i + (i % 3 - 1)*t*(m+1))
             for i in reversed(range(8)) for t in (0, 1, 2) for m in (1, 2)],
            columns=["subject", "time", "outcome", "y"])
        self.kw = dict(k_similarity=2, seed=3, epochs=2, walk_length=4, top_k=3)

    def test_default_and_original(self):
        original = fit_rankwalk(self.data, method="original", **self.kw)
        with patch("rankwalk.trajectory.train_gnn", wraps=train_gnn) as fit:
            both = fit_rankwalk(self.data.assign(cluster=9, regime=17), **self.kw)
        self.assertEqual(fit.call_count, 2)
        a, b = [call.args for call in fit.call_args_list]
        self.assertTrue(torch.equal(a[0], b[0]))
        self.assertFalse(torch.equal(a[1], b[1]))
        self.assertFalse(torch.equal(a[3], b[3]))
        self.assertEqual(both.shape, (8, 96))
        pd.testing.assert_frame_equal(both.iloc[:, :48], original)
        np.testing.assert_allclose(both.mean(), 0, atol=1e-10)
        self.assertEqual(both.index.tolist(), sorted(self.data.subject.unique()))

    def test_centering_precedes_windows_and_preserves_input(self):
        from rankwalk import build_temporal_graph_grid
        before = self.data.copy()
        with patch("rankwalk.trajectory.build_temporal_graph_grid",
                   wraps=build_temporal_graph_grid) as build:
            out = fit_rankwalk(self.data, grid=True, readout="interpolate", **self.kw)
        centered = build.call_args.args[0]
        np.testing.assert_allclose(centered.groupby(["subject", "outcome"]).y.mean(), 0)
        pd.testing.assert_frame_equal(before, self.data)
        self.assertEqual(out.shape, (8, 960))
        self.assertTrue(np.isfinite(out.to_numpy()).all())

    def test_variable_length(self):
        df = self.data.query("subject != 'p0' or time == 0")
        out = fit_rankwalk(df, readout="padded", standardize=False, **self.kw)
        self.assertEqual(out.shape, (8, 288))
        np.testing.assert_array_equal(out.loc["p0"].values.reshape(2, 144)[:, 48:], 0)

    def test_checks(self):
        with self.assertRaises(ValueError):
            fit_rankwalk(self.data, method="unknown")
        with self.assertRaises(ValueError):
            fit_rankwalk(self.data.assign(time=1), grid=True)
