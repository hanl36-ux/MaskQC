"""Tests for the Learned training data pipeline, training loop, inference and GUI.

Synthetic data only; no official challenge files. Torch tests run on CPU.
"""
import csv
import importlib
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import tifffile
from PIL import Image

from methods.learned import dataset as ds
from methods.learned.perturbation import dice

try:
    import torch  # noqa: F401
    import torchvision  # noqa: F401
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False


def blobs(shape=(60, 80), seed=0, n=4):
    rng = np.random.default_rng(seed)
    m = np.zeros(shape, np.int32)
    yy, xx = np.ogrid[:shape[0], :shape[1]]
    for i in range(1, n + 1):
        c = rng.integers(10, np.array(shape) - 10)
        m[(yy - c[0]) ** 2 + (xx - c[1]) ** 2 < 36] = i
    return m


def write_dataset(root, n=6, volume=True):
    img_dir, lab_dir = root / "images", root / "labels"
    img_dir.mkdir()
    lab_dir.mkdir()
    rng = np.random.default_rng(1)
    for i in range(n):
        m = blobs(seed=i)
        img = (m > 0) + rng.normal(0, 0.2, m.shape)
        Image.fromarray(((img - img.min()) / np.ptp(img) * 255).astype(np.uint8)).save(img_dir / f"s{i}.png")
        tifffile.imwrite(lab_dir / f"s{i}_mask.tif", m.astype(np.uint16))
    if volume:
        v = np.zeros((6, 40, 40), np.uint8)
        v[1:5, 10:30, 12:28] = 1
        tifffile.imwrite(img_dir / "vol.tif", (v + rng.normal(0, 0.2, v.shape)).astype(np.float32))
        tifffile.imwrite(lab_dir / "vol_label.tif", v)
    return img_dir, lab_dir


class TestPairing(unittest.TestCase):
    def test_pairing_key_strips_mask_suffixes(self):
        self.assertEqual(ds.pairing_key("Cell_01_mask.tif"), ("cell_01", True))
        self.assertEqual(ds.pairing_key("cell_01.png"), ("cell_01", False))
        self.assertEqual(ds.pairing_key("vol-3_labels_gt.nii.gz"), ("vol-3", True))
        self.assertEqual(ds.pairing_key("x.ome.tif"), ("x", False))
        self.assertEqual(ds.pairing_key("img7_seg.npy"), ("img7", True))

    def test_pair_folders_separate_and_shared(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img_dir, lab_dir = write_dataset(root)
            (img_dir / "orphan.png").write_bytes(b"")
            pairs, problems = ds.pair_folders(img_dir, lab_dir)
            self.assertEqual(len(pairs), 7)
            self.assertTrue(any("orphan" in p for p in problems))
            shared = root / "shared"
            shared.mkdir()
            for p in pairs[:3]:
                for f in (p.image, p.mask):
                    (shared / f.name).write_bytes(f.read_bytes())
            pairs2, problems2 = ds.pair_folders(shared, shared)
            self.assertEqual(len(pairs2), 3)
            self.assertEqual(problems2, [])
            self.assertTrue(all("mask" in p.mask.name or "label" in p.mask.name for p in pairs2))

    def test_manifest_groups_and_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img_dir, lab_dir = write_dataset(root, volume=False)
            with (root / "m.csv").open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["image", "mask", "group"])
                for i in range(6):
                    w.writerow([f"images/s{i}.png", f"labels/s{i}_mask.tif", f"specimen{i // 2}"])
            pairs = ds.read_manifest(root / "m.csv")
            self.assertEqual({p.group for p in pairs}, {"specimen0", "specimen1", "specimen2"})
            train, val = ds.split_pairs(pairs, 0.34, seed=3)
            self.assertEqual(len(train) + len(val), 6)
            self.assertFalse({p.group for p in train} & {p.group for p in val})
            self.assertEqual(len({p.group for p in val}), 1)
            self.assertEqual(ds.split_pairs(pairs, 0.34, seed=3), (train, val))
            with self.assertRaises(ValueError):  # pairs[:2] are one specimen
                ds.split_pairs(pairs[:2], 0.5, 0)
            self.assertEqual(ds.split_pairs(pairs[:2], 0, 0), (pairs[:2], []))


class TestSamples(unittest.TestCase):
    def test_fit_keeps_geometry(self):
        img = np.zeros((100, 200), np.float32)
        img[20:40, 50:150] = 1
        mask = (img > 0).astype(np.int32) * 3
        a, m = ds.fit_image(img, 64), ds.fit_mask(mask, 64)
        self.assertEqual(a.shape, (64, 64))
        self.assertEqual(m.shape, (64, 64))
        self.assertEqual(set(np.unique(m)), {0, 3})
        self.assertFalse(m[32:].any())  # padded bottom half stays empty
        self.assertGreater(np.corrcoef(a[:32].ravel(), (m[:32] > 0).ravel())[0, 1], 0.9)

    def test_normalize_constant_and_range(self):
        self.assertFalse(ds.normalize(np.full((5, 5), 7.0)).any())
        n = ds.normalize(np.arange(100, dtype=np.float32).reshape(10, 10))
        self.assertAlmostEqual(float(n.min()), 0)
        self.assertAlmostEqual(float(n.max()), 1)

    def test_make_group_scores_are_actual_dice(self):
        ref = blobs()
        cands, scores = ds.make_group(ref, np.random.default_rng(5), count=6, identity=1.0)
        self.assertEqual(len(cands), 6)
        self.assertIn(1.0, scores.tolist())
        for c, s in zip(cands, scores):
            self.assertAlmostEqual(dice(ref, c)[0], float(s), places=6)
            self.assertTrue(set(np.unique(c)) <= set(np.unique(ref)))
        again, scores2 = ds.make_group(ref, np.random.default_rng(5), count=6, identity=1.0)
        np.testing.assert_array_equal(scores, scores2)

    def test_every_error_type_runs(self):
        ref = blobs()
        rng = np.random.default_rng(0)
        for op in ds.ERRORS:
            if op == "cut":  # within-object only
                with self.assertRaises(ValueError):
                    ds.apply_error(ref, op, 3, rng)
                continue
            out = ds.apply_error(ref, op, 3, rng)
            self.assertEqual(out.shape, ref.shape)
        empty = np.zeros_like(ref)
        for op in ("spurious", "holes"):
            self.assertFalse(ds.apply_error(empty, op, 3, rng).any())
        vol = np.zeros((5, 20, 20), np.int32)
        vol[1:4, 5:15, 5:15] = 2
        for op in ("spurious", "holes"):
            self.assertEqual(ds.apply_error(vol, op, 2, rng).shape, vol.shape)


class TestToolModes(unittest.TestCase):
    """Training reuses the perturbation tool: local mix, within-object mix, adaptive, bands, slabs."""

    def setUp(self):
        from methods.learned.local_errors import components
        self.ref = blobs((96, 96), seed=2, n=6)
        self.items = components(self.ref)

    def test_local_mode_edits_two_or_more_objects(self):
        rng = np.random.default_rng(0)
        outs = [ds.generate_candidate(self.ref, self.items, "local", rng) for _ in range(10)]
        valid = [o for o in outs if o is not None]
        self.assertTrue(valid)
        for out in valid:
            changed = {int(l) for l in np.unique(self.ref[out != self.ref]) if l} | \
                      {int(l) for l in np.unique(out[out != self.ref]) if l}
            self.assertGreaterEqual(len(changed), 2)

    def test_within_mode_edits_one_object(self):
        tissue = np.zeros((96, 96), np.int32)
        tissue[10:86, 40:56] = 1   # one connected branched structure
        tissue[40:56, 10:86] = 1
        from methods.learned.local_errors import components
        items = components(tissue)
        rng = np.random.default_rng(3)
        outs = [ds.generate_candidate(tissue, items, "within", rng, ops=("boundary", "erode", "holes", "cut"))
                for _ in range(10)]
        valid = [o for o in outs if o is not None]
        self.assertTrue(valid, "within-object mix produced nothing on a single connected structure")
        for out in valid:
            self.assertFalse(np.array_equal(out, tissue))
            self.assertTrue(set(np.unique(out)) <= {0, 1})

    def test_adaptive_global_scales_per_object(self):
        rng = np.random.default_rng(1)
        out = ds.generate_candidate(self.ref, self.items, "global", rng, ops=("erode",), low=20, high=20,
                                    adaptive=True, peak=6)
        self.assertIsNotNone(out)
        self.assertLess(dice(self.ref, out)[0], 1)
        for label in np.unique(self.ref)[1:]:  # adaptive erosion keeps every object
            self.assertTrue((out == label).any(), label)

    def test_balanced_bands_spread_scores(self):
        rng = np.random.default_rng(4)
        scores = np.concatenate([ds.make_group(self.ref, rng, count=4, identity=0, balance=True, trials=8,
                                               modes=ds.MODES, high=12)[1] for _ in range(8)])
        self.assertGreater(np.ptp(scores), 0.3)
        self.assertTrue((scores < 0.9).any() and (scores >= 0.9).any())

    def test_every_mode_and_option_returns_actual_dice(self):
        for kwargs in (dict(modes=("global",)), dict(modes=("local",)), dict(modes=("within",)),
                       dict(modes=ds.MODES, adaptive=True, low=5, high=40), dict(modes=ds.MODES, balance=True)):
            cands, scores = ds.make_group(self.ref, np.random.default_rng(7), count=5, identity=0, **kwargs)
            self.assertEqual(len(cands), 5, kwargs)
            for c, s in zip(cands, scores):
                self.assertEqual(c.shape, self.ref.shape)
                self.assertAlmostEqual(dice(self.ref, c)[0], float(s), places=6)

    def test_slab_errors_reach_centre_slice_from_z(self):
        slab = np.zeros((7, 48, 48), np.int32)
        slab[:, 10:30, 10:30] = 1
        slab[4:, 10:30, 10:30] = 0  # object ends above the centre+1 slice
        centre = 3
        rng = np.random.default_rng(0)
        cands, scores = ds.make_group(slab[centre], rng, count=6, ops=("shift",), low=1, high=2,
                                      identity=0, slab=slab, center=centre, modes=("global",))
        for c, s in zip(cands, scores):
            self.assertEqual(c.shape, slab[centre].shape)
            self.assertAlmostEqual(dice(slab[centre], c)[0], float(s), places=6)
        # A Z shift can empty the centre slice, which pure 2D shifts never do.
        self.assertTrue(any(not c.any() for c in cands) or any(s < 0.5 for s in scores))

    def test_load_references_stores_slabs(self):
        with tempfile.TemporaryDirectory() as tmp:
            pairs, _ = ds.pair_folders(*write_dataset(Path(tmp)))
            refs = ds.load_references(pairs, 32, max_slices=3, log=lambda m: None, slab_half=2)
            slabs = [r for r in refs if "slab" in r]
            self.assertEqual(len(slabs), 3)
            for r in slabs:
                np.testing.assert_array_equal(r["slab"][r["center"]], r["mask"])

    def test_encode_channels_and_consensus(self):
        ref = blobs()
        cands = [ref, np.zeros_like(ref), ref]
        x = ds.encode(np.ones(ref.shape, np.float32), cands, True)
        self.assertEqual(x.shape, (3, 4) + ref.shape)
        fg = (ref > 0).astype(np.float32)
        np.testing.assert_allclose(x[1, 3], fg)          # others: ref, ref
        np.testing.assert_allclose(x[0, 3], fg / 2)      # others: empty, ref
        self.assertEqual(ds.encode(np.ones(ref.shape, np.float32), cands, False).shape[1], 3)

    def test_class_channels_show_label_and_disagreement(self):
        ref = np.zeros((20, 20), np.int32)
        ref[2:8, 2:8] = 1
        extra = ref.copy()
        extra[12:16, 12:16] = 3                       # a class region only this candidate has
        cands = [ref, ref.copy(), extra]
        names = ds.channels(True, True)
        self.assertEqual(names[-2:], ["label", "label_disagreement"])
        x = ds.encode(np.ones(ref.shape, np.float32), cands, True, True)
        self.assertEqual(x.shape, (3, len(names)) + ref.shape)
        label, disagree = x[:, -2], x[:, -1]
        self.assertAlmostEqual(float(label[2, 13, 13]), 1.0)          # 3 / largest ID 3
        self.assertAlmostEqual(float(label[0, 4, 4]), 1 / 3)
        self.assertEqual(float(disagree[2, 13, 13]), 1.0)             # both others differ
        self.assertEqual(float(disagree[0, 13, 13]), 0.5)             # one of two others differs
        self.assertEqual(float(disagree[0, 4, 4]), 0.0)               # everyone agrees
        # Without the option the old layout is unchanged.
        self.assertEqual(ds.encode(np.ones(ref.shape, np.float32), cands, True).shape[1], 4)

    def test_fine_errors_are_small_and_class_aware(self):
        from methods.learned.perturbation import dice
        rng = np.random.default_rng(0)
        ref = np.zeros((80, 80), np.int32)
        ref[10:60, 10:60] = 1
        ref[20:30, 20:30] = 2
        ref[40:44, 40:44] = 4                              # ID 3 is absent
        warped = [dice(ref, ds.apply_error(ref, "warp", 1, rng))[0] for _ in range(5)]
        self.assertTrue(all(0.85 < d <= 1 for d in warped), warped)
        relabelled = ds.apply_error(ref, "relabel", 1, rng)
        self.assertEqual((relabelled > 0).sum(), (ref > 0).sum())   # same shape, other class
        self.assertTrue(set(np.unique(relabelled)) <= {0, 1, 2, 4})
        seen = set()
        for _ in range(40):
            out = ds.apply_error(ref, "speck", 1, rng)
            self.assertEqual(out.shape, ref.shape)
            seen |= set(np.unique(out).tolist())
        self.assertIn(3, seen)                                      # a missing class can appear
        self.assertFalse(ds.apply_error(np.zeros_like(ref), "warp", 1, rng).any())
        vol = np.zeros((4, 30, 30), np.int32)
        vol[1:3, 5:20, 5:20] = 1
        for op in ds.FINE_OPS:
            self.assertEqual(ds.apply_error(vol, op, 1, rng).shape, vol.shape)

    def test_crop_windows_follow_disagreement(self):
        a = np.zeros((300, 400), np.int32)
        a[50:250, 50:350] = 1
        b = a.copy()
        b[200:230, 300:340] = 3                            # candidates differ only here
        corners = ds.pick_windows([a, b], 64, 2)
        y, x = corners[0]
        self.assertTrue(y <= 200 < y + 64 and x <= 300 < x + 64, corners)
        self.assertEqual(ds.cut(a, 280, 380, 64).shape, (64, 64))   # padded at the border
        sampled = ds.pick_windows([a, b], 64, 5, np.random.default_rng(0))
        self.assertEqual(len(sampled), 5)
        self.assertEqual(len(ds.pick_windows([a, a], 64, 3)), 3)    # agreement: boundaries
        self.assertEqual(len(ds.pick_windows([np.zeros_like(a)], 64, 3)), 1)

    def test_load_references_2d_and_3d(self):
        with tempfile.TemporaryDirectory() as tmp:
            pairs, _ = ds.pair_folders(*write_dataset(Path(tmp)))
            refs = ds.load_references(pairs, 32, max_slices=3, log=lambda m: None)
            self.assertEqual(len(refs), 6 + 3)
            for r in refs:
                self.assertEqual(r["image"].shape, (32, 32))
                self.assertTrue(r["mask"].any())


@unittest.skipUnless(HAVE_TORCH, "PyTorch not installed")
class TestTrainingAndInference(unittest.TestCase):
    def test_train_install_and_pipeline(self):
        from methods.learned import method
        from methods.learned.train import train, install
        from loader import demo
        from pipeline import run_pipeline
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img_dir, lab_dir = write_dataset(root)
            logs = []
            summary = train(dict(image_dir=str(img_dir), mask_dir=str(lab_dir), output=str(root / "runs"),
                                 size=64, epochs=2, repeats=1, groups_per_batch=4, candidates=3,
                                 pretrained=False, device="cpu", max_slices=2), log=logs.append)
            run = Path(summary["run"])
            for name in ("best.pt", "last.pt", "config.json", "history.csv", "split.csv", "summary.json"):
                self.assertTrue((run / name).is_file(), name)
            self.assertEqual(summary["epochs_run"], 2)
            target = install(summary["best"], root / "w" / "model.pt")
            with mock.patch.dict(os.environ, {"MASKQC_LEARNED_WEIGHTS": str(target)}):
                for volume in (False, True):
                    r = run_pipeline(*demo(volume), methods=["learned"])["learned"]
                    self.assertNotIn("error", r, r)
                    self.assertTrue(r["available"])
                    self.assertEqual(len(r["scores"]), 3)
                    self.assertTrue(all(0 <= s <= 1 for s in r["scores"]))
                    self.assertEqual(len(r["ranking"]), 3)

    def test_class_channels_train_and_predict(self):
        from methods.learned.method import predict
        from methods.learned.train import ranking_loss, train
        import torch
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img_dir, lab_dir = write_dataset(root)
            summary = train(dict(image_dir=str(img_dir), mask_dir=str(lab_dir), output=str(root / "runs"),
                                 size=32, epochs=1, repeats=1, candidates=3, class_channels=True,
                                 rank_margin=0.0, pretrained=False, device="cpu", max_slices=2),
                            log=lambda m: None)
            image = np.random.default_rng(0).random((32, 32)).astype(np.float32)
            mask = np.zeros((32, 32), np.int32)
            mask[5:20, 5:20] = 2
            scores, details = predict(image, [mask, mask * 0 + (mask > 0)], summary["best"])
            self.assertEqual(details["channels"][-2:], ["label", "label_disagreement"])
            self.assertEqual(len(scores), 2)
        # margin 0 keeps pairs that differ by less than 0.01; the default ignores them
        logits = torch.tensor([[0.0, 1.0]])
        targets = torch.tensor([[1.0, 0.995]])
        self.assertGreater(float(ranking_loss(logits, targets, 0.0)), 0)
        self.assertEqual(float(ranking_loss(logits, targets)), 0)

    def test_real_candidates_from_manifest(self):
        from scipy import ndimage as ndi
        from methods.learned.train import GroupSet, train
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rng = np.random.default_rng(3)
            rows = []
            for i in range(4):
                ref = blobs(seed=i)
                image = (ref > 0).astype(np.float32) + rng.random(ref.shape).astype(np.float32) * 0.1
                tifffile.imwrite(root / f"im{i}.tif", image)
                tifffile.imwrite(root / f"ref{i}.tif", ref)
                names = []
                eroded = ndi.binary_erosion(ref > 0, iterations=2) * ref
                for j, cand in enumerate([ref, np.roll(ref, 2, 1), np.roll(ref, 5, 0), eroded]):
                    tifffile.imwrite(root / f"c{i}_{j}.tif", cand.astype(np.int32))
                    names.append(f"c{i}_{j}.tif")
                rows.append(f"im{i}.tif,ref{i}.tif,g{i},{';'.join(names)}")
            (root / "m.csv").write_text("image,mask,group,candidates\n" + "\n".join(rows) + "\n")
            pairs = ds.read_manifest(root / "m.csv")
            self.assertEqual(len(pairs[0].candidates), 4)
            refs = ds.load_references(pairs, 32, log=lambda m: None)
            masks, scores = refs[0]["real"]
            self.assertEqual(float(scores[0]), 1.0)                       # the reference itself
            self.assertTrue(all(0 <= s < 1 for s in scores[1:]))
            cfg = dict(seed=0, candidates=3, consensus=True, class_channels=True, real_fraction=1.0,
                       repeats=1)
            x, y = GroupSet(refs, cfg, True)[0]
            self.assertEqual(x.shape[:2], (3, 6))
            self.assertTrue(set(np.round(y, 6)) <= set(np.round(scores, 6)))
            x, y = GroupSet(refs, cfg, False)[0]                          # validation: fixed, no aug
            np.testing.assert_allclose(y, scores[:3])
            summary = train(dict(manifest=str(root / "m.csv"), output=str(root / "runs"), size=32,
                                 epochs=1, repeats=1, candidates=4, real_fraction=1.0,
                                 class_channels=True, rank_margin=0.0, val_fraction=0.25,
                                 pretrained=False, device="cpu"), log=lambda m: None)
            self.assertTrue(Path(summary["best"]).is_file())

    def test_native_crop_train_and_predict(self):
        from methods.learned.method import predict
        from methods.learned.train import train
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img_dir, lab_dir = write_dataset(root)
            summary = train(dict(image_dir=str(img_dir), mask_dir=str(lab_dir), output=str(root / "runs"),
                                 crop=32, crops=3, epochs=1, repeats=1, candidates=3, class_channels=True,
                                 ops=["warp", "relabel", "speck", "dilate"], pretrained=False,
                                 device="cpu", max_slices=2), log=lambda m: None)
            ref = blobs()
            image = (ref > 0).astype(np.float32)
            scores, details = predict(image, [ref, np.roll(ref, 3, 1)], summary["best"])
            self.assertEqual(len(scores), 2)
            self.assertEqual(details["crop"], 32)
            self.assertTrue(1 <= len(details["windows"][0]) <= 3)
            vol = np.stack([ref] * 3)
            scores, details = predict(np.stack([image] * 3), [vol, vol[:, :, ::-1].copy()], summary["best"])
            plain = predict(image, [ref, np.roll(ref, 3, 1)], summary["best"], tta=False)[1]
            tta = predict(image, [ref, np.roll(ref, 3, 1)], summary["best"], tta=True)[1]
            self.assertFalse(plain["tta"])
            self.assertTrue(tta["tta"])
            self.assertEqual(len(tta["logits"]), 2)
            with mock.patch.dict(os.environ, {"MASKQC_LEARNED_TTA": "1"}):
                self.assertTrue(predict(image, [ref, ref], summary["best"])[1]["tta"])
            self.assertEqual(len(details["windows"]), len(details["slices"]))

    def test_stop_event_ends_training(self):
        import threading
        from methods.learned.train import train
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img_dir, lab_dir = write_dataset(root, volume=False)
            stop = threading.Event()
            stop.set()
            summary = train(dict(image_dir=str(img_dir), mask_dir=str(lab_dir), output=str(root / "r"),
                                 size=32, epochs=5, pretrained=False, device="cpu"),
                            log=lambda m: None, stop=stop)
            self.assertEqual(summary["epochs_run"], 0)


@unittest.skipUnless(HAVE_TORCH, "PyTorch not installed")
class TestPredictionTool(unittest.TestCase):
    """predict_gui core: custom files, dataset folder batch CSV, preview. Synthetic data only."""

    @classmethod
    def setUpClass(cls):
        from methods.learned.train import train
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        img_dir, lab_dir = write_dataset(root)
        cls.weights = train(dict(image_dir=str(img_dir), mask_dir=str(lab_dir), output=str(root / "runs"),
                                 size=32, epochs=1, repeats=1, candidates=3, pretrained=False, device="cpu"),
                            log=lambda m: None)["best"]
        # Loader layout: image/X.tif + segmentations/X_pred_*.tif
        data = root / "data"
        (data / "image").mkdir(parents=True)
        (data / "segmentations").mkdir()
        rng = np.random.default_rng(0)
        for name, shape in (("S2D", (40, 50)), ("S3D", (5, 40, 40))):
            ref = (rng.random(shape) > 0.7).astype(np.uint8)
            tifffile.imwrite(data / "image" / f"{name}.tif", ref.astype(np.float32) + rng.normal(0, .1, shape).astype(np.float32))
            for k in range(3):
                tifffile.imwrite(data / "segmentations" / f"{name}_pred_{k}.tif", np.roll(ref, k, axis=-1))
        cls.data = data

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_model_info_and_custom_files(self):
        from methods.learned.method import predict
        from methods.learned.predict_gui import load_custom, model_info, overlay, rank_rows
        self.assertIn("input 32 px", model_info(self.weights))
        seg = self.data / "segmentations"
        image, masks, ids = load_custom(self.data / "image" / "S3D.tif", sorted(seg.glob("S3D_pred_*.tif")))
        scores, details = predict(image, masks, self.weights)
        rows = rank_rows("S3D", image, ids, scores, details)
        self.assertEqual([r["rank"] for r in rows], [1, 2, 3])
        self.assertEqual(sorted(r["candidate_id"] for r in rows), sorted(ids))
        self.assertTrue(all(rows[i]["score"] >= rows[i + 1]["score"] for i in range(2)))
        picture, where = overlay(image, masks[0], size=64)
        self.assertLessEqual(max(picture.size), 64)
        self.assertTrue(where.startswith("z ="))
        with self.assertRaises(ValueError):
            load_custom(self.data / "image" / "S3D.tif", [seg / "S2D_pred_0.tif"])

    def test_batch_csv_covers_every_candidate(self):
        from methods.learned.predict_gui import score_dataset
        out = Path(self.tmp.name) / "pred.csv"
        result = score_dataset(self.data, self.weights, out, log=lambda m: None)
        self.assertEqual((result["scored"], result["failed"]), (2, 0))
        with out.open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 6)
        self.assertEqual({r["sample_id"] for r in rows}, {"S2D", "S3D"})
        for r in rows:
            self.assertTrue(0 <= float(r["score"]) <= 1)
            self.assertEqual(r["error"], "")

    def test_gui_builds(self):
        try:
            import tkinter as tk
            root = tk.Tk()
        except Exception as exc:
            self.skipTest(f"Tk unavailable: {exc}")
        try:
            root.withdraw()
            from methods.learned.predict_gui import App
            app = App(root)
            app.weights.set(self.weights)
            app.show_info()
            self.assertIn("Epoch", app.info.get())
            app.root_dir.set(str(self.data))
            app.list_samples()
            self.assertEqual(app.samples.size(), 2)
        finally:
            root.destroy()


class TestEvaluate(unittest.TestCase):
    def write(self, path, rows, fields):
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)

    def test_metrics_and_baselines(self):
        from methods.learned.evaluate import evaluate, format_summary
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            truth = {"a": [0.9, 0.7, 0.5], "b": [0.2, 0.8, 0.6]}
            perfect = {"a": [3, 2, 1], "b": [1, 3, 2]}
            self.write(root / "ans.csv", [dict(sample_id=s, candidate_id=f"{s}{i}", dice=d)
                                         for s, v in truth.items() for i, d in enumerate(v)],
                       ["sample_id", "candidate_id", "dice"])
            self.write(root / "pred.csv", [dict(sample_id=s, candidate_id=f"{s}{i}", score=p / 10, error="")
                                          for s, v in perfect.items() for i, p in enumerate(v)],
                       ["sample_id", "candidate_id", "score", "error"])
            rows, summary = evaluate(root / "pred.csv", root / "ans.csv", log=lambda m: None)
            self.assertAlmostEqual(summary["model"]["spearman"], 1.0)
            self.assertAlmostEqual(summary["model"]["top1"], 1.0)
            self.assertAlmostEqual(summary["model"]["regret"], 0.0)
            self.assertAlmostEqual(summary["random"]["top1"], 1 / 3)
            self.assertIn("model", format_summary(summary))
            # Reversed scores give perfect anti-correlation and a positive regret.
            self.write(root / "rev.csv", [dict(sample_id=s, candidate_id=f"{s}{i}", score=1 - p / 10, error="")
                                         for s, v in perfect.items() for i, p in enumerate(v)],
                       ["sample_id", "candidate_id", "score", "error"])
            _, rev = evaluate(root / "rev.csv", root / "ans.csv", log=lambda m: None)
            self.assertAlmostEqual(rev["model"]["spearman"], -1.0)
            self.assertGreater(rev["model"]["regret"], 0)

    def test_constant_and_tied_predictions_are_not_rewarded(self):
        from methods.learned.evaluate import sample_metrics
        truth = [0.9, 0.5, 0.1, 0.3]
        const = sample_metrics([1.0, 1.0, 1.0, 1.0], truth)
        self.assertEqual(const["spearman"], 0.0)        # counted, not skipped
        self.assertAlmostEqual(const["top1"], 0.25)     # random choice among four ties
        self.assertAlmostEqual(const["regret"], 0.9 - np.mean(truth))
        tie = sample_metrics([1.0, 1.0, 0.2, 0.1], truth)
        self.assertAlmostEqual(tie["top1"], 0.5)

    def test_logit_column_is_preferred(self):
        from methods.learned.evaluate import evaluate
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.write(root / "ans.csv", [dict(sample_id="s", candidate_id=c, dice=d)
                                         for c, d in (("a", 0.99), ("b", 0.98), ("c", 0.97))],
                       ["sample_id", "candidate_id", "dice"])
            # Saturated scores tie; logits keep the order.
            self.write(root / "pred.csv", [dict(sample_id="s", candidate_id=c, score=1.0, logit=l, error="")
                                          for c, l in (("a", 16.0), ("b", 15.0), ("c", 14.0))],
                       ["sample_id", "candidate_id", "score", "logit", "error"])
            _, summary = evaluate(root / "pred.csv", root / "ans.csv", log=lambda m: None)
            self.assertAlmostEqual(summary["model"]["spearman"], 1.0)
            self.assertAlmostEqual(summary["model"]["top1"], 1.0)

    def test_consensus_prefers_the_central_candidate(self):
        from methods.learned.evaluate import consensus_scores
        base = blobs()
        cands = [base, np.roll(base, 2, axis=1), np.roll(base, -2, axis=1), np.roll(base, 12, axis=1)]
        scores = consensus_scores(cands)
        self.assertEqual(int(np.argmax(scores)), 0)
        self.assertEqual(int(np.argmin(scores)), 3)


class TestUnavailable(unittest.TestCase):
    def test_missing_weights_reports_reason(self):
        from methods.learned import method
        from loader import demo
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict(os.environ, {"MASKQC_LEARNED_WEIGHTS": str(Path(tmp) / "none.pt")}):
                r = method.evaluate(*demo())
        self.assertFalse(r["available"])
        self.assertIsNone(r["scores"])
        self.assertTrue(r["details"]["reason"])


class TestGui(unittest.TestCase):
    def test_gui_builds_and_reads_settings(self):
        try:
            import tkinter as tk
            root = tk.Tk()
        except Exception as exc:  # no display or no Tk
            self.skipTest(f"Tk unavailable: {exc}")
        try:
            root.withdraw()
            gui = importlib.import_module("methods.learned.train_gui")
            app = gui.App(root)
            app.vars["output"].set("out")
            cfg = app.settings()
            self.assertEqual(cfg["epochs"], gui.DEFAULTS["epochs"])
            self.assertEqual(cfg["ops"], list(ds.ERRORS))
            self.assertEqual(cfg["modes"], list(ds.MODES))
            app.vars["epochs"].set("abc")
            with self.assertRaises(ValueError):
                app.settings()
        finally:
            root.destroy()


if __name__ == "__main__":
    unittest.main()
