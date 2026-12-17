import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np
import tifffile

from app import load_files, run_batch
from loader import demo


class App(unittest.TestCase):
    def test_load_files(self):
        image, masks, _ = demo()
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            tifffile.imwrite(tmp / "raw.tif", (image * 1000).astype(np.uint16))
            paths = []
            for i, m in enumerate(masks):
                paths.append(tmp / f"cand_{i}.tif")
                tifffile.imwrite(paths[-1], m.astype(np.uint8))
            np.save(tmp / "cand_npy.npy", masks[0])
            img, ms, meta = load_files(tmp / "raw.tif", paths + [tmp / "cand_npy.npy"])
            self.assertEqual(img.dtype, np.float32)
            self.assertAlmostEqual(float(img.max()), 1.0)
            self.assertEqual(len(ms), len(masks) + 1)
            self.assertTrue(all(m.dtype == np.int32 for m in ms))
            self.assertEqual(meta["candidate_ids"][0], "cand_0")
            self.assertEqual(meta["sample_id"], "raw")
            with self.assertRaises(ValueError):
                load_files(tmp / "raw.tif", paths[:1])
            tifffile.imwrite(tmp / "bad.tif", np.zeros((5, 5), np.uint8))
            with self.assertRaises(ValueError):
                load_files(tmp / "raw.tif", [paths[0], tmp / "bad.tif"])

    def test_run_batch_writes_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            logs = []
            summary = run_batch([demo, lambda: demo(True)], tmp, log=logs.append)
            self.assertEqual(len(summary), 2)
            self.assertTrue((Path(tmp) / "report.html").read_text(encoding="utf-8").lstrip().lower().startswith("<!doctype html>"))
            with open(Path(tmp) / "results.csv", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual({r["sample_id"] for r in rows}, {s["sample_id"] for s in summary})
            self.assertTrue(any("recommended" in m for m in logs))


if __name__ == "__main__":
    unittest.main()
