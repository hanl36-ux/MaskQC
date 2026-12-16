"""Behavioural tests for the Learned perturbation tools.

Covers what tests/test_learned_perturbation.py does not: that each operation has
its intended effect, random generation with target Dice bands, local mix and
seed reproducibility. Uses small synthetic label maps only; no official data.
"""
import ast
import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import tifffile
from scipy import ndimage as ndi

from methods.learned.local_errors import apply_local, components
from methods.learned.perturbation import OPS, dice, perturb
from methods.learned.random_masks import BANDS, create

HEADER = ["source", "candidate", "seed", "steps_op_radius_seed", "target", "in_target",
          "macro_dice", "dice_by_id", "changed_pixels", "preview_z", "local_changes", "local_seed"]


def labels_2d():
    """Four components, three IDs, all at least 8 pixels from the border."""
    m = np.zeros((64, 64), np.int32)
    m[8:20, 8:20] = 3
    m[8:20, 40:54] = 3
    m[36:56, 10:26] = 5
    m[36:50, 36:56] = 9
    return m


def labels_3d():
    m = np.zeros((12, 48, 48), np.int32)
    m[3:9, 8:20, 8:20] = 2
    m[3:9, 26:40, 26:40] = 6
    return m


def count_components(mask):
    return sum(ndi.label(mask == i)[1] for i in np.unique(mask) if i)


def boundary_zone(mask):
    """Pixels whose 3x3 (or 3x3x3) neighbourhood contains more than one value."""
    return ndi.maximum_filter(mask, size=3) != ndi.minimum_filter(mask, size=3)


class TestOperationEffects(unittest.TestCase):
    """Each operation changes the mask in the documented way."""

    def setUp(self):
        self.a = labels_2d()
        self.a.flags.writeable = False

    def test_erode_shrinks_every_label(self):
        b = perturb(self.a, "erode", 1, 0)
        for i in (3, 5, 9):
            self.assertLess(np.count_nonzero(b == i), np.count_nonzero(self.a == i))
        kept = b > 0
        np.testing.assert_array_equal(b[kept], self.a[kept])

    def test_dilate_grows_and_keeps_original_foreground(self):
        b = perturb(self.a, "dilate", 2, 0)
        self.assertGreater(np.count_nonzero(b), np.count_nonzero(self.a))
        fg = self.a > 0
        np.testing.assert_array_equal(b[fg], self.a[fg])

    def test_shift_moves_mask_by_radius_along_one_axis(self):
        for seed in range(4):
            b = perturb(self.a, "shift", 3, seed)
            matches = [np.array_equal(b, np.roll(self.a, s, axis=ax))
                       for ax in range(2) for s in (-3, 3)]
            self.assertEqual(sum(matches), 1, f"seed {seed}")

    def test_drop_removes_exactly_one_component(self):
        for seed in range(4):
            b = perturb(self.a, "drop", 1, seed)
            self.assertEqual(count_components(b), count_components(self.a) - 1)
            changed = b != self.a
            self.assertTrue(np.all(b[changed] == 0))
            parts, n = ndi.label(changed)
            self.assertEqual(n, 1)

    def test_drop_radius_counts_components(self):
        b = perturb(self.a, "drop", 3, 1)
        self.assertEqual(count_components(b), count_components(self.a) - 3)

    def test_boundary_changes_only_boundary_pixels(self):
        b = perturb(self.a, "boundary", 1, 0)
        changed = b != self.a
        self.assertTrue(changed.any())
        self.assertFalse(np.any(changed & ~boundary_zone(self.a)))

    def test_stronger_erosion_lowers_dice(self):
        d1 = dice(self.a, perturb(self.a, "erode", 1, 0))[0]
        d3 = dice(self.a, perturb(self.a, "erode", 3, 0))[0]
        self.assertLess(d3, d1)
        self.assertLess(d1, 1.0)

    def test_3d_operations_keep_ids_and_shape(self):
        a = labels_3d()
        for op in OPS:
            b = perturb(a, op, 1, 0)
            self.assertEqual(b.shape, a.shape)
            self.assertTrue(set(np.unique(b)) <= set(np.unique(a)))
            self.assertFalse(np.array_equal(a, b), op)

    def test_invalid_inputs_raise(self):
        with self.assertRaises(ValueError):
            perturb(self.a, "rotate", 1, 0)
        for radius in (0, -1, 1.5):
            with self.assertRaises(ValueError):
                perturb(self.a, "erode", radius, 0)
        for bad in (self.a.astype(np.float32), self.a[None, None], -self.a):
            with self.assertRaises(ValueError):
                perturb(bad, "erode", 1, 0)


class TestRandomGeneration(unittest.TestCase):
    """random_masks.create: outputs, target bands, de-duplication, reproducibility."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.mask = labels_2d()

    def tearDown(self):
        self.tmp.cleanup()

    def run_create(self, name, mask=None, **kwargs):
        mask = self.mask if mask is None else mask
        dest = self.root / name
        saved, hits, seed = create(mask, "synthetic.tif", dest, **kwargs)
        with (dest / "scores.csv").open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
            header = reader.fieldnames
        arrays = {r["candidate"]: tifffile.imread(dest / "masks" / r["candidate"]) for r in rows}
        return dest, saved, hits, seed, header, rows, arrays

    def test_outputs_match_scores_csv(self):
        dest, saved, hits, seed, header, rows, arrays = self.run_create(
            "out", count=8, low=1, high=4, seed=42)
        self.assertEqual(header, HEADER)
        self.assertEqual(seed, 42)
        self.assertEqual(saved, len(rows))
        self.assertGreater(saved, 0)
        self.assertEqual(len(list((dest / "masks").glob("*.tif"))), saved)
        self.assertEqual(len(list((dest / "diff").glob("*.png"))), saved)
        self.assertEqual(hits, sum(r["in_target"] == "True" for r in rows))
        for r in rows:
            b = arrays[r["candidate"]]
            self.assertAlmostEqual(dice(self.mask, b)[0], float(r["macro_dice"]), places=9)
            self.assertEqual(np.count_nonzero(b != self.mask), int(r["changed_pixels"]))

    def test_candidates_are_valid_and_distinct(self):
        _, _, _, _, _, rows, arrays = self.run_create("out", count=10, low=1, high=4, seed=3)
        digests = set()
        for b in arrays.values():
            self.assertTrue(b.any())
            self.assertFalse(np.array_equal(b, self.mask))
            self.assertTrue(set(np.unique(b)) <= set(np.unique(self.mask)))
            digests.add(hashlib.sha1(np.ascontiguousarray(b)).hexdigest())
        self.assertEqual(len(digests), len(arrays))

    def test_balanced_mode_cycles_bands_and_flags_hits(self):
        _, _, _, _, _, rows, _ = self.run_create("out", count=8, low=1, high=6, seed=42, mode=0)
        for r in rows:
            index = int(r["candidate"][:3]) - 1
            band = BANDS[index % 4]
            self.assertEqual(ast.literal_eval(r["target"]), band)
            score = float(r["macro_dice"])
            inside = band[0] <= score < band[1]
            self.assertEqual(r["in_target"] == "True", inside)

    def test_single_band_mode_targets_that_band(self):
        _, _, hits, _, _, rows, _ = self.run_create("out", count=4, low=1, high=2, seed=8, mode=2)
        self.assertGreater(hits, 0)
        for r in rows:
            self.assertEqual(ast.literal_eval(r["target"]), BANDS[0])

    def test_any_score_mode_has_no_target(self):
        _, _, hits, _, _, rows, _ = self.run_create("out", count=4, seed=5, mode=1)
        self.assertEqual(hits, len(rows))
        self.assertTrue(all(r["target"] == "" for r in rows))

    def test_same_seed_reproduces_and_new_seed_differs(self):
        *_, rows_a, arrays_a = self.run_create("a", count=5, low=1, high=4, seed=123)
        *_, rows_b, arrays_b = self.run_create("b", count=5, low=1, high=4, seed=123)
        *_, rows_c, arrays_c = self.run_create("c", count=5, low=1, high=4, seed=124)
        self.assertEqual(list(arrays_a), list(arrays_b))
        for name in arrays_a:
            np.testing.assert_array_equal(arrays_a[name], arrays_b[name])
        self.assertEqual([r["macro_dice"] for r in rows_a], [r["macro_dice"] for r in rows_b])
        same = list(arrays_a) == list(arrays_c) and all(
            np.array_equal(arrays_a[n], arrays_c[n]) for n in arrays_a)
        self.assertFalse(same)

    def test_volume_generation(self):
        a = labels_3d()
        _, saved, _, _, _, rows, arrays = self.run_create("vol", mask=a, count=3, seed=9, mode=1)
        self.assertGreater(saved, 0)
        for r in rows:
            self.assertEqual(arrays[r["candidate"]].shape, a.shape)
            self.assertTrue(0 <= int(r["preview_z"]) < a.shape[0])

    def test_invalid_settings_raise(self):
        with self.assertRaises(ValueError):
            create(np.zeros((16, 16), np.int32), "s", self.root / "empty")
        with self.assertRaises(ValueError):
            create(self.mask, "s", self.root / "range", low=5, high=2)
        (self.root / "exists").mkdir()
        with self.assertRaises(FileExistsError):
            create(self.mask, "s", self.root / "exists")


class TestLocalMix(unittest.TestCase):
    """local_errors and create(local=True): separate errors on separate components."""

    def setUp(self):
        self.a = labels_2d()

    def test_components_lists_every_connected_part(self):
        items = components(self.a)
        self.assertEqual(len(items), 4)
        self.assertEqual(sorted(label for label, _, _ in items), [3, 3, 5, 9])
        for label, region, local in items:
            self.assertTrue(np.all(self.a[region][local] == label))

    def test_apply_local_changes_distinct_components_once_per_op(self):
        items = components(self.a)
        before = self.a.copy()
        ops = ["erode", "dilate", "shift", "drop"]
        result, changes = apply_local(self.a, items, ops, 1, 2, seed=11)
        np.testing.assert_array_equal(self.a, before)
        self.assertGreaterEqual(len(changes), 2)
        self.assertEqual(len({c["component"] for c in changes}), len(changes))
        self.assertEqual(len({c["op"] for c in changes}), len(changes))
        self.assertTrue(set(np.unique(result)) <= set(np.unique(self.a)))
        touched = {c["component"] for c in changes}
        for index, (label, region, local) in enumerate(items):
            if index not in touched:
                self.assertTrue(np.all(result[region][local] == label), index)

    def test_apply_local_is_reproducible(self):
        items = components(self.a)
        ops = ["erode", "dilate", "boundary"]
        r1, c1 = apply_local(self.a, items, ops, 1, 3, seed=21)
        r2, c2 = apply_local(self.a, items, ops, 1, 3, seed=21)
        np.testing.assert_array_equal(r1, r2)
        self.assertEqual(c1, c2)

    def test_create_local_records_at_least_two_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "local"
            saved, _, _ = create(self.a, "s", dest, count=4, low=1, high=2, seed=5, local=True)
            self.assertGreater(saved, 0)
            with (dest / "scores.csv").open(encoding="utf-8-sig", newline="") as f:
                rows = list(csv.DictReader(f))
            for r in rows:
                changes = json.loads(r["local_changes"])
                self.assertGreaterEqual(len(changes), 2)
                self.assertEqual(len({c["component"] for c in changes}), len(changes))
                self.assertNotEqual(r["local_seed"], "")

    def test_local_mix_requires_two_components_and_two_ops(self):
        single = np.zeros((32, 32), np.int32)
        single[8:20, 8:20] = 1
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                create(single, "s", Path(tmp) / "one", local=True)
            with self.assertRaises(ValueError):
                create(self.a, "s", Path(tmp) / "op", ops=["erode"], local=True)


if __name__ == "__main__":
    unittest.main()
