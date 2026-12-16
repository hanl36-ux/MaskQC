import tempfile
import unittest
from pathlib import Path
import tifffile
from loader import demo, samples, load


class Reader(unittest.TestCase):
    def test_stack(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            image, masks, _ = demo(True)
            for folder in ("image", "segmentations", "sample_groundtruth"):
                (p/folder).mkdir()
            tifffile.imwrite(p/"image/X.tif", image, photometric="minisblack")
            for i,m in enumerate(masks):
                tifffile.imwrite(p/f"segmentations/X_pred_{i}.tif", m, photometric="minisblack")
            raw, labels, meta = load(next(samples(p)), 2)
            self.assertEqual(raw.shape, (2,48,48))
            self.assertTrue(meta["preview"])
            self.assertEqual(len(labels), 3)
