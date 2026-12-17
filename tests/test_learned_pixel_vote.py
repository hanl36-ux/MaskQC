"""Tests for the Learned disagreement-pixel voting model. Synthetic data only; CPU."""
import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from methods.learned import pixel_vote as pv
from methods.learned.perturbation import dice

try:
    import torch  # noqa: F401
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False


def scene(seed, shape=(64, 64)):
    rng = np.random.default_rng(seed)
    m = np.zeros(shape, np.int32)
    yy, xx = np.ogrid[:shape[0], :shape[1]]
    for label in (1, 2):
        c = rng.integers(14, 50, 2)
        m[(yy - c[0]) ** 2 + (xx - c[1]) ** 2 < 100] = label
    image = (m * 0.4 + rng.normal(0, 0.1, shape)).astype(np.float32)
    return image, m


class TestExpectedDice(unittest.TestCase):
    def test_one_hot_posterior_gives_true_dice(self):
        _, ref = scene(0)
        cand = np.roll(ref, 3, 1)
        classes = 3
        post = np.stack([(ref == c).astype(float) for c in range(classes)])
        sums = np.array([[[float((post[c] * (cand == c)).sum()), float(post[c].sum()), float((cand == c).sum())]
                          for c in range(classes)]])
        self.assertAlmostEqual(pv._expected_dice(sums)[0], dice(ref, cand)[0], places=9)

    def test_inputs(self):
        _, ref = scene(1)
        x, dis = pv.inputs(np.zeros(ref.shape), [ref, ref, np.roll(ref, 1, 0)], 3)
        self.assertEqual(x.shape, (5,) + ref.shape)
        np.testing.assert_allclose(x[1:4].sum(0), 1)
        self.assertEqual(dis.sum(), (ref != np.roll(ref, 1, 0)).sum())


@unittest.skipUnless(HAVE_TORCH, "PyTorch not installed")
class TestTrainPredict(unittest.TestCase):
    def test_train_and_predict(self):
        import tifffile
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = []
            for i in range(4):
                image, ref = scene(i)
                paths = {}
                for name, arr in (("img", image), ("ref", ref), ("a", np.roll(ref, 2, 1)), ("b", np.roll(ref, 5, 0))):
                    paths[name] = root / f"{name}{i}.tif"
                    tifffile.imwrite(paths[name], arr)
                rows.append(dict(image=paths["img"], mask=paths["ref"], group=str(i),
                                 candidates=f"{paths['a']};{paths['b']}"))
            with open(root / "m.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
            r = pv.train(dict(manifest=str(root / "m.csv"), output=str(root / "runs"), crop=32, epochs=1,
                              steps=2, batch=2, base=8, device="cpu", val_fraction=0.25, windows=2),
                         log=lambda m: None)
            image, ref = scene(9)
            scores, details = pv.predict(image, [ref, np.roll(ref, 4, 1), np.roll(ref, 8, 0)], r["best"])
            self.assertEqual(len(scores), 3)
            self.assertTrue(all(0 <= s <= 1 for s in scores))
            vol = np.stack([ref] * 3)
            s3, d3 = pv.predict(np.stack([image] * 3), [vol, np.roll(vol, 3, 2)], r["best"])
            self.assertEqual(len(s3), 2)
            self.assertEqual(len(d3["slices"]), 3)


if __name__ == "__main__":
    unittest.main()
