import unittest
import numpy as np
from loader import demo
from pipeline import run_pipeline

try:
    import scipy  # noqa: F401
    HAVE_SCIPY = True
except ImportError:
    HAVE_SCIPY = False


def textured_disc(shape=(64, 64), radius=14, seed=0):
    """Noisy textured disc on a smooth background: boundary visible in texture."""
    rng = np.random.default_rng(seed)
    y, x = np.indices(shape)
    disc = ((x - 32) ** 2 + (y - 32) ** 2) < radius ** 2
    img = 0.4 + 0.05 * rng.standard_normal(shape)
    img[disc] += 0.25 * rng.standard_normal(disc.sum())
    img = np.clip(img, 0, None).astype(np.float32)
    img /= img.max()
    return img, disc.astype(np.int32)


@unittest.skipUnless(HAVE_SCIPY, "scipy not installed")
class Traditional(unittest.TestCase):
    def run_trad(self, image, masks, meta):
        r = run_pipeline(image, masks, meta, methods=["traditional"])["traditional"]
        self.assertNotIn("error", r, r)
        self.assertTrue(r["available"])
        return r

    def meta(self, n, ndim, kind="binary"):
        return dict(sample_id="t", candidate_ids=[f"c{i}" for i in range(n)], ndim=ndim,
                    mask_type=kind, spacing=None, background=0, full_shape=None, preview=False)

    def test_demo_prefers_correct_2d(self):
        r = self.run_trad(*demo(False))
        self.assertEqual(r["ranking"][0], "B")

    def test_demo_volume_runs(self):
        # Volumes are agreement-led, so on the demo (shifts 5, 0, 10) the middle
        # candidate wins; only check that a full ranking is produced.
        r = self.run_trad(*demo(True))
        self.assertEqual(len(r["ranking"]), 3)

    def test_volume_majority_correct(self):
        img, ref = textured_disc(seed=5)
        vol = np.stack([img] * 6)
        good = np.stack([ref] * 6)
        near = np.stack([np.roll(ref, 1, axis=1)] * 6)
        near2 = np.stack([np.roll(ref, -1, axis=0)] * 6)
        bad = np.stack([np.roll(ref, 9, axis=1)] * 6)
        r = self.run_trad(vol, [bad, near, good, near2], self.meta(4, 3))
        self.assertEqual(r["ranking"][-1], "c0")
        self.assertEqual(r["details"]["weights"]["agreement"], 0.95)

    def test_shifted_eroded_dilated(self):
        from scipy import ndimage as ndi
        img, ref = textured_disc()
        cands = [np.roll(ref, 6, axis=1), ref,
                 ndi.binary_erosion(ref, iterations=4).astype(np.int32),
                 ndi.binary_dilation(ref, iterations=4).astype(np.int32)]
        r = self.run_trad(img, cands, self.meta(4, 2))
        self.assertEqual(r["ranking"][0], "c1")

    def test_fragments_penalised(self):
        img, ref = textured_disc(seed=1)
        noisy = ref.copy()
        noisy[2:4, 2:4] = 1
        noisy[60:62, 5:7] = 1
        noisy[5:7, 58:60] = 1
        r = self.run_trad(img, [noisy, ref], self.meta(2, 2))
        s = r["scores"]
        self.assertGreater(s[1], s[0])

    def test_semantic_ids_preserved_and_heatmaps(self):
        img, ref = textured_disc(seed=2)
        a = ref * 4
        b = np.roll(ref, 5, axis=0) * 4
        r = self.run_trad(img, [a, b], self.meta(2, 2, "semantic"))
        self.assertEqual(a.max(), 4)
        self.assertEqual(r["details"]["classes"], [4])
        for h in r["heatmaps"]:
            self.assertEqual(h.shape, img.shape)
            self.assertTrue(np.all((h >= 0) & (h <= 1)))

    def test_single_and_empty_candidates(self):
        img, ref = textured_disc(seed=3)
        r = self.run_trad(img, [ref], self.meta(1, 2))
        self.assertEqual(len(r["scores"]), 1)
        empty = np.zeros_like(ref)
        r = self.run_trad(img, [empty, empty], self.meta(2, 2))
        self.assertEqual(r["scores"], [0.5, 0.5])

    def test_volume_reports_slices(self):
        img, ref = textured_disc(seed=4)
        vol = np.stack([img] * 5)
        masks = [np.stack([ref] * 5), np.stack([np.roll(ref, 6, axis=1)] * 5)]
        r = self.run_trad(vol, masks, self.meta(2, 3))
        self.assertEqual(r["ranking"][0], "c0")
        self.assertTrue(r["details"]["slices"])
        self.assertIn("continuity", r["details"]["feature_scores"]["c0"])


if __name__ == "__main__":
    unittest.main()
