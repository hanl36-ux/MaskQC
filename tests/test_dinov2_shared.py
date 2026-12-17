"""Checks for shared image features and offline ranking diagnostics."""
import unittest
from unittest.mock import patch

import numpy as np

from methods.dinov2 import diagnostics as d, shared


class SharedTests(unittest.TestCase):
    def test_order_and_candidate_count_do_not_change_scores(self):
        rng = np.random.default_rng(1)
        image = rng.random((40, 60), dtype=np.float32)
        layers = {k: rng.normal(size=(40, 60, 8)).astype(np.float32) for k in (1, 3, 6, 9, 12)}
        layers[12] /= np.linalg.norm(layers[12], axis=2, keepdims=True)
        a = np.zeros_like(image, dtype=int)
        a[10:28, 14:48] = 1
        b = np.roll(a, 7, axis=1)
        with patch.object(shared.encoder, "load_model"), patch.object(
                shared.encoder, "encode_layers", return_value=layers) as encode:
            result = shared.score(image, [a, b])
            encode.assert_called_once()
            self.assertEqual(result["geometry"]["box_yxyx"], [0, 0, 40, 60])
            self.assertEqual(result["predictions"][::-1], shared.score(image, [b, a])["predictions"])
            self.assertEqual(result["predictions"][:1], shared.score(image, [a])["predictions"])
            with self.assertRaises(ValueError):
                shared.score(image, [a * 0])

    def test_neighbors_leave_self_out_even_at_corners(self):
        near = shared.neighbors(np.ones((8, 9, 2)))
        self.assertTrue(np.all((near >= 0) & (near < 72)))
        self.assertFalse(np.any(near == np.arange(72)[:, None]))
        self.assertTrue(all(len(set(row)) == 3 for row in near))
        self.assertTrue(np.all(near[0] % 9 < 4))


class DiagnosticsTests(unittest.TestCase):
    def test_tolerance_and_ties(self):
        scores = [[1, 1, 0]]
        dice = [[.99, 1., .98]]
        gap, loss, w = d.decisions(scores, dice)
        self.assertEqual(gap.item(), 0)
        self.assertEqual(d.hits(loss, w, 0)[0].item(), .5)
        hit, random = d.hits(loss, w, .01)
        self.assertEqual(hit.item(), 1)
        self.assertAlmostEqual(random.item(), 2 / 3)
        gap, loss, w = d.decisions(scores, dice, pairs=True)
        np.testing.assert_allclose(gap, [[0, 1, 1]])
        np.testing.assert_allclose(d.hits(loss, w, 0)[0], [[.5, 1, 1]])
        with self.assertRaises(ValueError):
            d.decisions([[np.nan, 0]], [[1, .5]])

    def test_calibration_excludes_entire_batch(self):
        margin = np.arange(12).reshape(4, 3)
        outcome = np.zeros_like(margin)
        groups = ["a", "a", "b", "b"]
        original = d.held_out(margin, outcome, groups)
        outcome[:2] = 1
        changed = d.held_out(margin, outcome, groups)
        for before, after in zip(original, changed):
            np.testing.assert_allclose(before[:2], after[:2])
            self.assertTrue(np.all(before[2:] < after[2:]))
        np.testing.assert_allclose(d.interval(np.ones_like(margin), margin >= 0), [1, 1])

    def test_fusion_ignores_units(self):
        scores = np.array([[[3, 2, 1]], [[1, 3, 2]], [[1, 2, 2]]])
        expected = [[5 / 3, 7.5 / 3, 5.5 / 3]]
        np.testing.assert_allclose(d.fuse(scores), expected)
        scores[0] *= 1000
        np.testing.assert_allclose(d.fuse(scores), expected)
