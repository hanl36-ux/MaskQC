"""Tests for the Learned domain check, consensus fallback, checkpoint ensembles and backbones.

Synthetic data only; no official challenge files. Torch tests run on CPU.
"""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from methods.learned import domain
from methods.learned.dataset import Pair

try:
    import torch  # noqa: F401
    import torchvision  # noqa: F401
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False


def phase_map(seed, shape=(64, 64)):
    """Three classes in large regions, like a multi-phase SEM map."""
    rng = np.random.default_rng(seed)
    m = np.ones(shape, np.int32)
    m[: shape[0] // 2] = 2
    m[rng.integers(5, 20):rng.integers(30, 50), rng.integers(5, 20):rng.integers(30, 50)] = 3
    return m


def instances(shape=(64, 64), n=20):
    """Many small numbered objects, like instance masks of cells or vesicles."""
    m = np.zeros(shape, np.int32)
    for i in range(n):
        y, x = 3 + (i // 5) * 12, 3 + (i % 5) * 12
        m[y:y + 4, x:x + 4] = i + 1
    return m


class TestDomainProfile(unittest.TestCase):
    def setUp(self):
        import tifffile
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.pairs = []
        for i in range(4):
            path = root / f"m{i}.tif"
            tifffile.imwrite(path, phase_map(i).astype(np.uint8))
            self.pairs.append(Pair(path, path, str(i)))
        self.profile = domain.build_profile(self.pairs, log=lambda m: None)

    def tearDown(self):
        self.tmp.cleanup()

    def test_profile(self):
        self.assertEqual(self.profile["ndim"], [2])
        self.assertEqual(self.profile["n"], 4)
        self.assertEqual(self.profile["min"][0], 3)

    def test_similar_input_inside(self):
        ok, why, found = domain.check(self.profile, [phase_map(9), phase_map(10)])
        self.assertTrue(ok, why)
        self.assertEqual(set(found), set(domain.FEATURES))

    def test_other_data_outside(self):
        ok, why, _ = domain.check(self.profile, [instances(), instances()])
        self.assertFalse(ok)
        self.assertTrue(any(r.startswith("labels") for r in why))
        vol = np.stack([phase_map(1)] * 3)
        ok, why, _ = domain.check(self.profile, [vol, vol])
        self.assertFalse(ok)
        self.assertIn("3D input", why[0])

    def test_no_profile_is_inside(self):
        self.assertTrue(domain.check(None, [instances()])[0])

    def test_sidecar(self):
        weights = Path(self.tmp.name) / "w.pt"
        domain.sidecar(weights).write_text(json.dumps(self.profile))
        self.assertEqual(domain.read_profile(weights, {}), self.profile)
        self.assertEqual(domain.read_profile(weights, {"domain": {"x": 1}}), {"x": 1})


@unittest.skipUnless(HAVE_TORCH, "PyTorch not installed")
class TestFallbackAndEnsemble(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import tifffile
        from methods.learned.train import train
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        (root / "images").mkdir()
        (root / "labels").mkdir()
        rng = np.random.default_rng(0)
        for i in range(4):
            tifffile.imwrite(root / "images" / f"s{i}.tif", rng.random((64, 64)).astype(np.float32))
            tifffile.imwrite(root / "labels" / f"s{i}.tif", phase_map(i).astype(np.uint8))
        cls.runs = [train(dict(image_dir=str(root / "images"), mask_dir=str(root / "labels"),
                               output=str(root / f"runs{s}"), size=32, epochs=1, repeats=1, candidates=3,
                               pretrained=False, device="cpu", seed=s), log=lambda m: None)
                    for s in (1, 2)]

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_checkpoint_has_profile(self):
        from methods.learned.method import load
        _, meta, _ = load(self.runs[0]["best"])
        self.assertEqual(meta["domain"]["ndim"], [2])

    def test_in_domain_ensemble(self):
        from methods.learned.method import predict
        image = np.random.default_rng(1).random((64, 64)).astype(np.float32)
        masks = [phase_map(7), np.roll(phase_map(7), 4, 1)]
        a, da = predict(image, masks, self.runs[0]["best"])
        b, db = predict(image, masks, self.runs[1]["best"])
        both, d = predict(image, masks, os.pathsep.join([self.runs[0]["best"], self.runs[1]["best"]]))
        self.assertTrue(d["domain"]["inside"])
        self.assertIsNone(d["fallback"])
        self.assertEqual(d["ensemble"], 2)
        np.testing.assert_allclose(d["logits"], (np.array(da["logits"]) + np.array(db["logits"])) / 2, rtol=1e-6)

    def test_out_of_domain_falls_back_to_consensus(self):
        from methods.learned.evaluate import consensus_scores
        from methods.learned.method import evaluate, predict, OutOfDomain
        image = np.zeros((64, 64), np.float32)
        masks = [instances(), instances(n=18), np.roll(instances(), 2, 0)]
        scores, details = predict(image, masks, self.runs[0]["best"])
        self.assertEqual(details["fallback"], "consensus")
        self.assertFalse(details["domain"]["inside"])
        np.testing.assert_allclose(scores, consensus_scores(masks))
        with self.assertRaises(OutOfDomain):
            predict(image, masks, self.runs[0]["best"], domain_mode="unavailable")
        self.assertIsNone(predict(image, masks, self.runs[0]["best"], domain_mode="off")[1]["fallback"])
        env = {"MASKQC_LEARNED_WEIGHTS": self.runs[0]["best"], "MASKQC_LEARNED_DOMAIN": "unavailable"}
        with mock.patch.dict(os.environ, env):
            r = evaluate(image, masks, {})
        self.assertFalse(r["available"])
        self.assertIn("training domain", r["details"]["reason"])


    def test_backbone_choice(self):
        from methods.learned.method import predict
        from methods.learned.train import build_model, train
        with self.assertRaises(ValueError):
            build_model(4, backbone="vgg")
        root = Path(self.tmp.name)
        r = train(dict(image_dir=str(root / "images"), mask_dir=str(root / "labels"), output=str(root / "r34"),
                       size=32, epochs=1, repeats=1, candidates=3, pretrained=False, device="cpu",
                       backbone="resnet34"), log=lambda m: None)
        image = np.random.default_rng(2).random((64, 64)).astype(np.float32)
        scores, details = predict(image, [phase_map(3), np.roll(phase_map(3), 3, 0)], r["best"])
        self.assertEqual(len(scores), 2)



class TestRecombination(unittest.TestCase):
    def test_counts_match_dice_and_window_update(self):
        from methods.learned.perturbation import dice
        from methods.learned.train import _add_counts, _dice_from_counts, _label_counts
        rng = np.random.default_rng(0)
        ref = phase_map(1, (80, 90))
        base = np.roll(ref, 2, 1)
        self.assertAlmostEqual(_dice_from_counts(_label_counts(ref, base)), dice(ref, base)[0], places=12)
        new = base.copy()
        new[20:50, 30:60] = rng.integers(0, 4, (30, 30))
        y, x = slice(10, 60), slice(20, 70)
        counts = _add_counts(_label_counts(ref, base), _label_counts(ref[y, x], base[y, x]), -1)
        counts = _add_counts(counts, _label_counts(ref[y, x], new[y, x]), 1)
        self.assertAlmostEqual(_dice_from_counts(counts), dice(ref, new)[0], places=12)


@unittest.skipUnless(HAVE_TORCH, "PyTorch not installed")
class TestTop1Loss(unittest.TestCase):
    def test_prefers_best_first(self):
        import torch
        from methods.learned.train import top1_loss
        y = torch.tensor([[0.97, 0.96, 0.90]])
        good = top1_loss(torch.tensor([[3.0, 1.0, 0.0]]), y)
        bad = top1_loss(torch.tensor([[1.0, 3.0, 0.0]]), y)
        self.assertLess(float(good), float(bad))

    def test_training_with_recombined_candidates(self):
        import csv
        import tifffile
        from methods.learned.train import GroupSet, train
        from methods.learned import dataset as ds
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = []
            rng = np.random.default_rng(0)
            for i in range(4):
                ref = phase_map(i, (96, 96))
                files = {}
                for name, arr in (("img", rng.random((96, 96)).astype(np.float32)), ("ref", ref.astype(np.uint8)),
                                  ("a", np.roll(ref, 2, 1).astype(np.uint8)), ("b", np.roll(ref, 3, 0).astype(np.uint8)),
                                  ("c", np.roll(ref, -2, 0).astype(np.uint8))):
                    files[name] = root / f"{name}{i}.tif"
                    tifffile.imwrite(files[name], arr)
                rows.append(dict(image=files["img"], mask=files["ref"], group=str(i),
                                 candidates=";".join(str(files[k]) for k in "abc")))
            with open(root / "m.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
            cfg = dict(manifest=str(root / "m.csv"), output=str(root / "runs"), crop=64, candidates=3,
                       real_fraction=1.0, mix_fraction=1.0, epochs=1, repeats=1, pretrained=False, device="cpu")
            refs = ds.load_references(ds.read_manifest(cfg["manifest"]), 0, crop=64, log=lambda m: None)
            x, y = GroupSet(refs, cfg, True).mixed_group(refs[0], refs[0]["real"], np.random.default_rng(1))
            self.assertEqual(x.shape[0], 3)
            self.assertTrue(((y >= 0) & (y <= 1)).all())
            self.assertTrue(Path(train(cfg, log=lambda m: None)["best"]).is_file())
            # Fewer real candidates (3) than the group size (4): training recombines them.
            small = dict(cfg, candidates=4, mix_fraction=0.0)
            x, y = GroupSet(refs, small, True)[0]
            self.assertEqual(x.shape[0], 4)
            self.assertTrue(((y >= 0) & (y <= 1)).all())


if __name__ == "__main__":
    unittest.main()
