import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from methods.dinov2 import (
    mask_control,
    scale,
    scale_external,
    scale_report,
    scale_shift,
    weights,
)


class TestScale(unittest.TestCase):
    def test_cover_odd_shape_and_last_short_slab(self):
        counts = np.zeros((31, 56))
        for tile in scale.partitions(counts.shape, (2, 3)):
            counts[tile] += 1
        np.testing.assert_array_equal(counts, 1)
        a = np.arange(11 * 31 * 56).reshape(11, 31, 56)
        views = list(scale.planes(a, 5))
        self.assertEqual([n for _, n in views], [5, 5, 1])
        np.testing.assert_allclose(sum(v * n for v, n in views), a.sum(0))

    def test_mask_only_identical_and_short_slab_weighting(self):
        m = np.ones((9, 32, 31), bool)
        with patch.object(scale.encoder, "load_model", side_effect=AssertionError):
            f = scale.volume_masks([m, m, m])
            np.testing.assert_array_equal(
                scale.summarize({"mask": f})["scores"]["mask"], 0
            )
        m[-1] = False
        with patch.object(
            scale, "mask_features", side_effect=lambda a, w: a[0].mean()
        ) as mock:
            np.testing.assert_allclose(scale.volume_masks([m, m]), 8 / 9)
            self.assertEqual(mock.call_count, 2)
        with self.assertRaises(ValueError):
            scale.volume_masks([m, m[:-1]])

    def test_consensus_control_and_tied_leaders(self):
        a = np.eye(10, dtype=np.int32)
        b = a * 2
        np.testing.assert_allclose(mask_control.overlap([a, a, b], True), [0.5, 0.5, 0])
        np.testing.assert_allclose(mask_control.overlap([a, a, b], False), 1)
        self.assertEqual(scale.mask_only([a, b])["leaders"], [0, 1])
        with self.assertRaises(ValueError):
            scale.mask_only([a])

    def test_mask_render_preserves_internal_boundaries(self):
        a = np.zeros((24, 24), int)
        a[4:20, 4:12] = 1
        a[4:20, 12:20] = 2
        np.testing.assert_array_equal(scale.mask_view(a), scale.mask_view(a * 7))
        self.assertFalse(np.array_equal(scale.mask_view(a), scale.mask_view(a > 0)))

    def test_shift_has_no_wraparound(self):
        a = np.ones((4, 5, 12), dtype=bool)
        b = scale_shift.shifted(a, 3)
        self.assertFalse(b[..., :3].any())
        self.assertTrue(b[..., 3:].all())
        with self.assertRaises(ValueError):
            scale_shift.shifted(a, 0)

    def test_full_volume_endpoints_and_no_wrapping(self):
        from scipy.ndimage import binary_dilation, binary_erosion

        m = np.random.default_rng(42).random((11, 12, 13)) > 0.4
        np.testing.assert_array_equal(scale_report.surface(m), m & ~binary_erosion(m))
        np.testing.assert_array_equal(scale_report.expand(m), binary_dilation(m))
        good, bad = scale_report.volume_quality([m, m & False], m)
        self.assertEqual(good, (1, 1, 0))
        self.assertEqual(bad, (0, 0, 1))

    def test_top1_and_composite_disagree_and_ties_split(self):
        q = [[0.96, 0.4, 0.3], [0.95, 0.99, 0], [0.3, 0.1, 0.9], [0.1, 0.1, 0.9]]
        r = scale_report.measure([2, 1, 0, -1], q)
        self.assertEqual(r["top1"], 1)
        self.assertEqual(r["multi_top1"], 0)
        r = scale_report.measure([1, 1, 1, 1], q)
        self.assertEqual(r["top1"], 0.25)
        self.assertEqual(r["pair"], 0.5)
        self.assertEqual(r["within01"], 0.5)

    def test_external_split_and_freeze(self):
        a, b, c = map(
            set, (scale_external.TRAIN, scale_external.VALID, scale_external.TEST)
        )
        self.assertFalse(a & b or a & c or b & c)
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            for file in ("dragon.json", "dragon.npz"):
                (out / file).write_bytes(b"test")
            scale_report.freeze("membrane", out, [("dragon",)])
            (out / "dragon.json").write_bytes(b"altered")
            with self.assertRaises(ValueError):
                scale_report.freeze("membrane", out, [("dragon",)])

    @unittest.skipUnless(
        (weights.directory() / "model.safetensors").exists(), "offline weights missing"
    )
    def test_real_volume_permutation(self):
        image = np.random.default_rng(8).random((3, 38, 40), dtype=np.float32)
        masks = [image > t for t in (0.25, 0.5, 0.75)]
        a = scale.volume(image, masks, depth=2, width=8)
        b = scale.volume(image, masks[::-1], depth=2, width=8)
        json.dumps(a, allow_nan=False)
        self.assertEqual(set(a["scores"]), {"mask", "tiles", "global"})
        for name, scores in a["scores"].items():
            np.testing.assert_allclose(scores, b["scores"][name][::-1], atol=1e-6)


class TestCombinedEntry(unittest.TestCase):
    def test_routes_and_fusion(self):
        from methods.dinov2.__main__ import compare_modes

        a = np.eye(12, dtype=np.int32)
        masks = [a, a]
        self.assertEqual(compare_modes(masks)["leaders"], [0, 1])
        with patch.object(
            scale,
            "volume",
            return_value={"scores": {"global": [1, 2], "tiles": [2, 1]}},
        ) as run:
            result = compare_modes([a[None], a[None]], a[None], 16)
            self.assertEqual(run.call_args.args[2], 16)
            self.assertEqual(run.call_args.args[1][0].dtype, bool)
            self.assertEqual(result["scores"]["fusion"], [0, 0])
