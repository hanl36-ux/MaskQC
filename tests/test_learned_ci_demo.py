import unittest
import numpy as np

from methods.learned.perturbation import perturb, dice


class TestLearnedCIDemo(unittest.TestCase):

    def test_perturbation_runs(self):
        mask = np.zeros((20, 20), dtype=np.uint8)
        mask[5:15, 5:15] = 1

        result = perturb(mask, "shift", 1, 42)

        self.assertEqual(result.shape, mask.shape)
        self.assertEqual(result.dtype, mask.dtype)
        self.assertEqual(dice(mask, mask)[0], 1)


if __name__ == "__main__":
    unittest.main()
