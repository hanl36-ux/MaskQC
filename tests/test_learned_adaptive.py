import unittest
import numpy as np
from scipy import ndimage as ndi
from methods.learned.adaptive import adaptive_object, within_object
from methods.learned.local_errors import components


class AdaptiveTests(unittest.TestCase):
    def test_thin_structure_and_scale(self):
        for width, expected in [(3, 1), (10, 1), (50, 6), (100, 12)]:
            source = np.ones((width, 120), bool)
            result, radius = adaptive_object(source, "erode", 12, 42)
            self.assertEqual(radius, expected)
            self.assertTrue(result.any())
            self.assertEqual(ndi.label(result)[1], 1)

    def test_single_component(self):
        for shape in [(100, 150), (25, 100, 150)]:
            mask = np.zeros(shape, np.uint8)
            mask[..., 10:90, 10:80] = 9
            if mask.ndim == 2:
                mask[48:51, 80:140] = 9
            else:
                mask[11:14, 48:51, 80:140] = 9
            items = components(mask)
            self.assertEqual(len(items), 1)
            result, edits = within_object(mask, items, ["cut", "hole"], 8, 12, 42, True)
            self.assertEqual(len(edits), 2)
            self.assertGreater(ndi.label(result)[1], 1)
            self.assertTrue((ndi.binary_fill_holes(result) & (result == 0)).any())
            self.assertEqual(sum(e["changed"] for e in edits), np.count_nonzero(result != mask))
