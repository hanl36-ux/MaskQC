"""Offline tests for DINOv2 geometry, failure modes, integration and real inference."""
from importlib.util import find_spec
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from loader import demo
from methods.dinov2 import encoder, method, spatial, weights
from pipeline import run_pipeline


def run(image, masks, kind="binary", ids=None, **extra):
    meta = dict(ndim=image.ndim, sample_id="test", background=0, mask_type=kind,
                candidate_ids=ids or list(range(len(masks))), spacing=None,
                full_shape=image.shape, preview=False)
    result = run_pipeline(image, masks, dict(meta, **extra), methods=["dinov2"])["dinov2"]
    if "error" in result:
        raise AssertionError(result["error"])
    json.dumps(result["details"], allow_nan=False)
    return result


def fixture_grid(model, image, resized):
    """Two synthetic features to isolate patch math. Never used by inference."""
    h, w = resized
    y, x = spatial._overlaps(len(image), h), spatial._overlaps(image.shape[1], w)
    p = (y @ image @ x.T) / np.outer(y.sum(1), x.sum(1))
    features = np.stack((p, 1 - p), axis=-1)
    return features, features / np.linalg.norm(features, axis=-1, keepdims=True)


def disk_case():
    """Independent reference with inward, outward and translation errors."""
    y, x = np.indices((130, 170))
    distance_sq = (x - 74)**2 + (y - 64)**2
    aligned = (distance_sq < 28**2).astype(np.int32)
    masks = [np.roll(aligned, 12, axis=1), (distance_sq < 21**2).astype(np.int32),
             aligned, np.roll(aligned, 35, axis=1), (distance_sq < 35**2).astype(np.int32)]
    return aligned.astype(np.float32), masks


def assert_alignment(case, result):
    """Rank by the image even with five nonempty masks."""
    case.assertTrue(result["available"], result["details"])
    case.assertEqual(result["ranking"][0], 2)
    shifted, eroded, aligned, far, dilated = [c["image_score"] for c in result["details"]["candidates"]]
    for wrong in (shifted, eroded, far, dilated):
        case.assertGreater(aligned, wrong)
    case.assertGreater(shifted, far)
    case.assertTrue(all(c["resolved_slices"] == 1 for c in result["details"]["candidates"]))


class Geometry(unittest.TestCase):
    def test_padding_does_not_lose_area_or_add_background(self):
        for length, resized in ((79, 263), (407, 448), (740, 518), (5, 1)):
            axis = spatial._overlaps(length, resized)
            np.testing.assert_allclose(axis.sum(axis=0), 1, atol=1e-6)
            self.assertEqual(len(axis), (resized + 13) // 14)
        mask = np.zeros((103, 179), bool)
        mask[-30:, -27:] = True
        with patch.object(spatial, "encode", fixture_grid):
            view = spatial.View(None, mask.astype(np.float32), (0, 0, *mask.shape))
        p = view.project(mask)
        self.assertAlmostEqual(float((p * view.area).sum()), mask.sum(), places=3)
        self.assertAlmostEqual(float(p[-1, -1]), 1, places=5)
        np.testing.assert_allclose(view.project(np.ones_like(mask)), 1, atol=1e-5)
        self.assertTrue(any(view.geometry["pad_bottom_right"]))

    def test_local_features_and_no_wraparound(self):
        a = np.zeros((8, 8), np.float32)
        a[0, 0] = 1
        self.assertEqual(spatial._near(a).sum(), 4)
        image = np.zeros((448, 448), np.float32)
        image[:, 224:] = 1
        with patch.object(spatial, "encode", fixture_grid):
            view = spatial.View(None, image, (0, 0, 448, 448))
        stats, risk = view.measure(view.project(image > 0))
        self.assertAlmostEqual(stats["cos_inner_outer"], 0)
        self.assertAlmostEqual(stats["cos_boundary_inner"], 2**-0.5, places=5)
        self.assertAlmostEqual(stats["cos_boundary_outer"], 2**-0.5, places=5)
        self.assertAlmostEqual(stats["explained_variance"], 1, places=5)
        self.assertAlmostEqual(stats["edge"], 0.5)
        # Unit, orthogonal prototypes and an equally mixed interface.
        expected = (2 + 2 * (1 - 2**-0.5)) / 8
        self.assertAlmostEqual(stats["region_separation"], expected, places=5)
        self.assertAlmostEqual(stats["score"], (0.75 * 0.5 + 0.25 * expected)**0.5, places=5)
        self.assertTrue((risk[:, :15] == 0).all())

    def test_disjoint_support_for_soft_and_patch_aligned_boundaries(self):
        for row in ([0, 0, 0.4, 1, 1], [0, 0, 0, 1, 1]):
            p = np.array([row], dtype=np.float32)
            mass = np.zeros_like(p)
            mass[:, 1:] += np.abs(np.diff(p))
            mass[:, :-1] += np.abs(np.diff(p))
            wi, wb, wo = spatial._region_weights(p, np.ones_like(p), mass)
            self.assertTrue(all(w.sum() > 0 for w in (wi, wb, wo)))
            self.assertFalse(np.any(wi * wb + wi * wo + wb * wo))
            self.assertEqual(np.count_nonzero(wb), 1 if 0.4 in row else 2)

    def test_region_similarity_changes_score_with_fixed_local_edges(self):
        image = np.zeros((448, 448), np.float32)
        image[:, 224:] = 1
        with patch.object(spatial, "encode", fixture_grid):
            view = spatial.View(None, image, (0, 0, 448, 448))
        p = view.project(image != 0)
        distinct, _ = view.measure(p)
        view.features[:] = [1, 0]
        identical, _ = view.measure(p)
        self.assertEqual(identical["edge"], distinct["edge"])
        self.assertEqual(identical["explained_variance"], distinct["explained_variance"])
        self.assertEqual(identical["region_separation"], 0)
        self.assertLess(identical["score"], distinct["score"])


class SimulatedFeatures(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(encoder, "load_model", return_value=object()))
        self.encode = self.enterContext(patch.object(spatial, "encode", side_effect=fixture_grid))

    def test_aligned_beats_erosion_dilation_and_translation(self):
        assert_alignment(self, run(*disk_case()))
        self.assertEqual(self.encode.call_count, 1)

    def test_image_encoded_once_and_scores_follow_masks(self):
        image, masks, meta = demo()
        original = [a.copy() for a in [image, *masks]]
        result = run(image, masks, ids=meta["candidate_ids"])
        self.assertTrue(result["available"])
        self.assertEqual(result["ranking"], ["B", "A", "C"])
        self.assertEqual(self.encode.call_count, 1)
        other = run(image, masks[::-1], ids=["foo", "bar", "baz"], sample_id="changed")
        self.assertEqual(other["scores"], result["scores"][::-1])
        for a, b in zip(original, [image, *masks]):
            np.testing.assert_array_equal(a, b)
        for heatmap in result["heatmaps"]:
            self.assertEqual(heatmap.shape, image.shape)
            self.assertEqual(heatmap.dtype, np.float32)
            self.assertGreater(heatmap.max(), 0)

    def test_volume_tracks_each_slice_and_preview(self):
        image, masks, meta = demo(volume=True)
        image[2] = 0
        result = run(image, masks, ids=meta["candidate_ids"], preview=True)
        self.assertEqual(result["ranking"], ["B", "A", "C"])
        self.assertEqual(self.encode.call_count, 3)
        d = result["details"]
        self.assertTrue(d["preview"])
        self.assertEqual(d["evaluated_slices"], list(range(4)))
        self.assertEqual(d["encoded_slices"], [0, 1, 3])
        self.assertEqual(d["candidates"][0]["review_first"], [2])
        self.assertEqual(d["candidates"][0]["resolved_slices"], 3)
        self.assertEqual(result["heatmaps"][0].shape, image.shape)

    def test_zoom_cache_ties_and_crop_coordinates(self):
        image = np.zeros((261, 345), np.float32)
        image[120:126, 30:38] = 1
        mask = image.astype(np.int32)
        result = run(image, [mask, mask.copy()], ids=["Z", "A"])
        d = result["details"]
        self.assertTrue(result["available"])
        self.assertEqual(result["ranking"], ["Z", "A"])
        self.assertEqual(d["zoom_encodings"], 1)
        self.assertEqual(self.encode.call_count, 2)
        region = d["candidates"][0]["slices"][0]["regions"][0]
        self.assertIsNone(region["global"]["score"])
        self.assertEqual(region["crops"][0]["box_yxyx"], [98, 14, 154, 70])
        self.assertGreater(region["crops"][0]["inner_patches"], 0)
        self.assertTrue((result["heatmaps"][0][:80] == 0).all())

    def test_semantic_and_instance_ids_kept_separate(self):
        image = np.zeros((80, 96), np.float32)
        image[15:50, 5:24] = 0.5
        image[15:40, 40:75] = 1.0
        mask = np.zeros_like(image, np.int32)
        mask[image == 0.5] = 1000000000
        mask[image == 1] = 4
        for kind in ("semantic", "instance"):
            result = run(image, [mask], kind)
            regs = result["details"]["candidates"][0]["slices"][0]["regions"]
            self.assertEqual([r["label"] for r in regs], [4, 1000000000])
            self.assertAlmostEqual(result["scores"][0], np.mean([r["score"] for r in regs]))
        self.assertEqual(run(image, [mask])["scores"], run(image, [np.sign(mask)])["scores"])

    def test_empty_full_tiny_or_constant_abstain(self):
        image, masks, _ = demo()
        invalid = [masks[0] * 0, np.ones_like(masks[0]), masks[0] * 0]
        invalid[2][12, 10] = 1
        for a, group in ((image, invalid), (image * 0, masks)):
            r = run(a, group)
            self.assertFalse(r["available"])
            self.assertIsNone(r["scores"])
            self.assertIsNone(r["heatmaps"])
            self.assertTrue(r["details"]["reason"])
        r = run(image, [masks[1], *invalid])
        self.assertEqual(r["scores"][1:], [0.0] * 3)
        self.assertEqual(r["heatmaps"][1:], [None] * 3)
        for c in r["details"]["candidates"][1:]:
            self.assertTrue(c["abstained"])
            self.assertIsNone(c["score"])

    def test_volume_heatmap_memory_bound(self):
        image, masks, _ = demo(volume=True)
        full = run(image, masks)
        with patch.object(method, "MAP_BUDGET", 1):
            bounded = run(image, masks)
        self.assertEqual(full["scores"], bounded["scores"])
        self.assertEqual(bounded["heatmaps"], [None] * len(masks))
        self.assertIn("omitted", bounded["details"]["heatmaps"])


    def test_three_four_and_duplicate_majority_do_not_change_evidence(self):
        image, masks = disk_case()
        base = run(image, masks[:3])
        for group in (masks[:4], masks + [masks[3]] * 6):
            result = run(image, group)
            self.assertEqual(result["scores"][:3], base["scores"])
            self.assertEqual(result["ranking"][0], 2)
            for i in range(3):
                self.assertEqual(result["details"]["candidates"][i],
                                 base["details"]["candidates"][i])
                np.testing.assert_array_equal(result["heatmaps"][i], base["heatmaps"][i])
        self.assertEqual(self.encode.call_count, 3)

    def test_features_and_adjacent_planes_reset_on_gap(self):
        image, masks, _ = demo()
        x = np.stack([image, image, image * 0, image])
        m = np.stack([masks[1]] * 4)
        result = run(x, [m])
        d = result["details"]
        c = d["candidates"][0]
        self.assertEqual(dict(zip(d["feature_names"], c["feature_vector"])), c["features"])
        self.assertEqual(len(c["feature_vector"]), 15)
        self.assertAlmostEqual(c["features"]["adjacent_foreground_cosine"], 1, places=5)
        self.assertNotIn("adjacent_foreground_cosine", c["slices"][3])
        self.assertEqual(c["features"]["support_fraction"], 0.75)
        self.assertEqual(c["features"]["image_score"], result["scores"][0])
        self.assertIsNone(c["features"]["scale_gap"])
        self.assertTrue(0 <= c["features"]["boundary_variance"] <= 1)

    def test_multiple_scales_cache_and_peak_coordinates(self):
        y, x = np.indices((560, 620))
        image = (((y-130)**2 + (x-130)**2 < 80**2) |
                 ((y-420)**2 + (x-480)**2 < 75**2)).astype(np.float32)
        mask = image.astype(np.int32)
        result = run(image, [mask] * 4)
        d = result["details"]
        self.assertEqual(d["zoom_encodings"], 2)
        self.assertEqual(self.encode.call_count, 3)
        c = d["candidates"][0]
        region = c["slices"][0]["regions"][0]
        self.assertEqual(len(region["crops"]), 2)
        self.assertIsNotNone(c["features"]["scale_gap"])
        self.assertAlmostEqual(c["score"], (region["global"]["score"] + region["local_score"]) / 2)
        y, x, b, r = region["peak"]["box_yxyx"]
        self.assertTrue(0 <= y < b <= 560 and 0 <= x < r <= 620)
        self.assertAlmostEqual(result["heatmaps"][0][y:b, x:r].max(), region["peak"]["risk"])

    def test_separate_tiny_targets_have_two_crops(self):
        image = np.zeros((340, 340), np.float32)
        image[31:35, 30:35] = 1
        image[221:225, 220:225] = 1
        result = run(image, [image.astype(np.int32)])
        c = result["details"]["candidates"][0]
        self.assertEqual(len(c["slices"][0]["regions"][0]["crops"]), 2)
        self.assertTrue(result["available"])

    def test_disputes_only_annotate_review_regions(self):
        from methods.dinov2.review import review_regions
        image, masks, _ = demo(volume=True)
        m = masks[1]
        with patch.object(method, "MAP_BUDGET", 1):
            r = run(image, [m, m * 255])
        self.assertEqual(r["heatmaps"], [None, None])
        regions = list(review_regions(r, [m, m * 255]))
        self.assertTrue(regions)
        self.assertFalse(any(p["disputed"] for p in regions))
        shifted = run(image, [m, 1 - m])
        self.assertTrue(any(p["disputed"] for p in review_regions(shifted, [m, 1 - m])))
        self.assertEqual(r["scores"][0], shifted["scores"][0])


class Cohorts(unittest.TestCase):
    def test_export_excludes_unseen_ids_before_loading(self):
        from methods.dinov2.export import select
        records = [("CryoET001",), ("CryoET008",)]
        self.assertEqual(select(records, "cryoet", ["CryoET008"]), [records[1]])
        with self.assertRaisesRegex(ValueError, "Outside regression"):
            select(records, "cryoet", ["CryoET001"])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            select(records * 2, "cryoet", ["CryoET008"])
        with self.assertRaisesRegex(ValueError, "Missing"):
            select(records, "cryoet", [])


    def test_known_id_on_a_different_image_is_blocked(self):
        from methods.dinov2.export import REGRESSION, verify_source
        self.assertEqual({k: len(v) for k, v in REGRESSION.items()},
                         {"sem": 169, "cryoet": 5, "ct": 2})
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "img_0001.tif"
            raw.write_bytes(b"other specimen")
            with self.assertRaisesRegex(ValueError, "Source mismatch"):
                verify_source(("img_0001", raw, [None] * 4), "sem")
            with self.assertRaisesRegex(ValueError, "candidate set"):
                verify_source(("img_0001", raw, [None] * 3), "sem")


class OfflineModel(unittest.TestCase):
    def test_missing_or_invalid_weights(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, MASKQC_DINOV2_DIR=tmp):
            for missing in (True, False):
                if not missing:
                    for name in weights.SHA256:
                        (Path(tmp) / name).write_bytes(b"invalid")
                r = run(*demo()[:2])
                self.assertFalse(r["available"])
                self.assertIsNone(r["scores"])
                self.assertIsNone(r["heatmaps"])
                self.assertIn("missing" if missing else "checksum", r["details"]["reason"])

    def test_missing_package(self):
        with patch.object(encoder, "load_model", side_effect=ImportError("torch")):
            r = run(*demo()[:2])
        self.assertFalse(r["available"])
        self.assertIn("torch", r["details"]["reason"])


class PretrainedCPU(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        missing = [pkg for pkg in ("torch", "transformers", "safetensors") if find_spec(pkg) is None]
        if missing:
            raise unittest.SkipTest(f"Missing pretrained inference packages: {', '.join(missing)}")
        if not all((weights.directory() / f).is_file() for f in weights.SHA256):
            raise unittest.SkipTest("Run python -m methods.dinov2.weights for pretrained inference")

    def test_real_feature_and_map_invariance_across_four_candidates(self):
        image, masks = disk_case()
        before = run(image, masks[:3])
        after = run(image, masks[:4])
        self.assertTrue(before["available"] and after["available"])
        self.assertEqual(before["scores"], after["scores"][:3])
        for i in range(3):
            self.assertEqual(before["details"]["candidates"][i]["feature_vector"],
                             after["details"]["candidates"][i]["feature_vector"])
            np.testing.assert_array_equal(before["heatmaps"][i], after["heatmaps"][i])

    def test_real_aligned_beats_erosion_dilation_and_translation(self):
        assert_alignment(self, run(*disk_case()))

    def test_pretrained_cpu_2d_and_3d(self):
        model = encoder.load_model()
        self.assertFalse(model.training)
        self.assertTrue(all(not p.requires_grad and p.device.type == "cpu" for p in model.parameters()))
        for volume in (False, True):
            image, masks, meta = demo(volume=volume)
            r = run(image, masks, ids=meta["candidate_ids"])
            self.assertTrue(r["available"], r["details"])
            self.assertEqual(r["ranking"], ["B", "A", "C"])
            shifted, correct, far = r["scores"]
            self.assertGreater(correct, shifted)
            self.assertGreater(shifted, far)
            self.assertEqual(r["details"]["embedding_dim"], 384)
            self.assertEqual(len(r["details"]["encoded_slices"]), 4 if volume else 1)
            self.assertTrue(all(h.shape == image.shape for h in r["heatmaps"]))
