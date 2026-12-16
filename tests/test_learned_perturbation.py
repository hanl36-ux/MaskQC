import tempfile
import unittest
from pathlib import Path

import numpy as np

from methods.learned.perturbation import OPS, dice, generate, perturb, read_mask


class TestPerturbation(unittest.TestCase):
    def test_arrays(self):
        for shape in [(24, 30), (12, 24, 30)]:
            for dtype in [bool, np.uint8, np.int32]:
                a = np.zeros(shape, dtype=dtype)
                a[..., 4:16, 5:18] = 1
                if dtype != bool:
                    a[..., 9:12, 8:15] = 7
                original = a.copy()
                a.flags.writeable = False
                for op in OPS:
                    b = perturb(a, op, 2, 42)
                    np.testing.assert_array_equal(b, perturb(a, op, 2, 42))
                    self.assertTrue(np.isin(b, [0, 1, 7]).all())
                    self.assertEqual(a.dtype, b.dtype)
                    self.assertEqual(a.shape, b.shape)
                np.testing.assert_array_equal(a, original)

    def test_scores(self):
        a = np.array([[1, 1, 7, 0]])
        b = np.array([[1, 7, 7, 0]])
        self.assertAlmostEqual(dice(a, b)[0], 2/3)
        self.assertEqual(dice(a*0, b*0), (1, {}))
        self.assertEqual(dice(a, b*0)[0], 0)
        self.assertEqual(dice(a, a)[0], 1)

    def test_batch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = np.zeros((8, 17, 20), dtype=np.uint16)
            a[2:6, 4:12, 3:15] = 500
            np.save(root / "sample.npy", a)
            dest = root / "output"
            generate(root, dest)
            self.assertEqual(len(list(dest.glob("*.tif"))), 10)
            for p in dest.glob("*.tif"):
                self.assertEqual(read_mask(p).shape, a.shape)
            self.assertRaises(FileExistsError, generate, root, dest)
