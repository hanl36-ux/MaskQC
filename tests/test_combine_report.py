import base64
import csv
import subprocess
import sys
import tempfile
import unittest
import zlib
from pathlib import Path

import numpy as np
import tifffile

from loader import demo
from pipeline import combine
from report import card, page, png_uri

ROOT = Path(__file__).resolve().parents[1]


def result(ranking, fallback=None, confidence=None, available=True):
    if not available:
        return dict(available=False, scores=None, ranking=[], details={"reason": "test"})
    details = {"fallback": fallback}
    if confidence:
        details["confidence"] = {"level": confidence}
    scores = [1 - ranking.index(c) / 10 for c in ("A", "B", "C")]
    return dict(available=True, scores=scores, ranking=ranking, details=details)


class Combine(unittest.TestCase):
    def test_priority_and_agreement(self):
        r = combine({"traditional": result(["B", "A", "C"]), "dinov2": result(["A", "B", "C"]),
                     "learned": result(["A", "C", "B"], confidence="high")})
        self.assertEqual((r["primary"], r["top"], r["confidence"], r["review"]), ("learned", "A", "high", False))
        self.assertEqual(r["ranking"], ["A", "C", "B"])

    def test_disagreement_flag(self):
        r = combine({"traditional": result(["B", "A", "C"]), "dinov2": result(["C", "B", "A"]),
                     "learned": result(["A", "C", "B"])})
        self.assertTrue(r["review"])
        self.assertIn("Most other methods put a different candidate first", r["reasons"][0])

    def test_calibrated_confidence_rules(self):
        others = {"traditional": result(["B", "A", "C"]), "dinov2": result(["C", "B", "A"])}
        r = combine(dict(others, learned=result(["A", "C", "B"], confidence="high")))
        self.assertFalse(r["review"])
        self.assertIn("different candidate first", r["notes"][0])
        r = combine(dict(others, learned=result(["A", "C", "B"], confidence="low")))
        self.assertTrue(r["review"])
        self.assertEqual(len(r["reasons"]), 1)
        self.assertIn("low ranking confidence", r["reasons"][0])
        r = combine({"traditional": result(["A", "B", "C"]), "dinov2": result(["A", "C", "B"]),
                     "learned": result(["A", "C", "B"], confidence="low")})
        self.assertTrue(r["review"])
        self.assertEqual(r["notes"], [])

    def test_uncalibrated_level_uses_agreement(self):
        r = combine({"traditional": result(["B", "A", "C"]), "dinov2": result(["B", "C", "A"]),
                     "learned": result(["A", "C", "B"], confidence="uncalibrated")})
        self.assertTrue(r["review"])
        self.assertIn("Most other methods", r["reasons"][0])

    def test_fallback_moves_to_next_method(self):
        r = combine({"traditional": result(["B", "A", "C"]), "dinov2": result([], available=False),
                     "learned": result(["A", "B", "C"], fallback="consensus")})
        self.assertEqual(r["primary"], "traditional")
        self.assertTrue(r["review"])
        self.assertIn("learned: input outside the training domain", r["reasons"][0])
        r = combine({"traditional": result([], available=False), "dinov2": result([], available=False),
                     "learned": result(["A", "B", "C"], fallback="consensus")})
        self.assertEqual(r["primary"], "learned")
        self.assertTrue(r["review"])
        self.assertIn("fallback", r["reasons"][0])

    def test_nothing_available(self):
        r = combine({n: result([], available=False) for n in ("traditional", "dinov2", "learned")})
        self.assertIsNone(r["primary"])
        self.assertTrue(r["review"])


class Report(unittest.TestCase):
    def test_png(self):
        uri = png_uri(np.arange(12, dtype=np.uint8).reshape(3, 4))
        raw = base64.b64decode(uri.split(",", 1)[1])
        self.assertEqual(raw[:8], b"\x89PNG\r\n\x1a\n")
        start = raw.index(b"IDAT") + 4
        length = int.from_bytes(raw[start - 8:start - 4], "big")
        self.assertEqual(len(zlib.decompress(raw[start:start + length])), 3 * (1 + 4 * 3))

    def test_card_and_page(self):
        for volume in (False, True):
            image, masks, meta = demo(volume)
            results = {"traditional": result(["B", "A", "C"]), "dinov2": result([], available=False),
                       "learned": result(["A", "C", "B"], confidence="low")}
            html = page([card(image, masks, meta, results, combine(results))])
            self.assertIn("demo", html)
            self.assertIn("Recommended: <b>A</b> by <b>learned</b>", html)
            self.assertEqual(html.count("data:image/png;base64,"), 1 + len(masks) + 1)

    def test_many_candidates_and_overview(self):
        image, masks, meta = demo()
        masks = masks * 2
        meta = dict(meta, candidate_ids=list("ABCDEF"))
        ranking = list("FEDCBA")
        results = {"learned": dict(available=True, scores=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6], ranking=ranking,
                                   details={"confidence": {"level": "medium"}})}
        html = page([card(image, masks, meta, results, combine(results))])
        self.assertEqual(html.count("data:image/png;base64,"), 1 + 4 + 1)
        self.assertIn("2 more candidates are listed in the table only", html)
        self.assertIn('href="#s-demo"', html)
        self.assertLess(html.index("<th>F</th>"), html.index("<th>A</th>"))  # table follows the ranking


class Batch(unittest.TestCase):
    def test_main_all_csv_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "data"
            (root / "image").mkdir(parents=True)
            (root / "segmentations").mkdir()
            image, masks, _ = demo()
            for name in ("s1", "s2"):
                tifffile.imwrite(root / "image" / f"{name}.tif", image)
                for k, m in enumerate(masks):
                    tifffile.imwrite(root / "segmentations" / f"{name}_pred_{k}.tif", m.astype(np.uint8))
            out_csv, out_html = Path(tmp) / "r.csv", Path(tmp) / "r.html"
            run = subprocess.run([sys.executable, "main.py", "--root", str(root), "--all",
                                  "--csv", str(out_csv), "--report", str(out_html)],
                                 cwd=ROOT, capture_output=True, text=True, timeout=600)
            self.assertIn(run.returncode, (0, 1), run.stderr)
            with open(out_csv, encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 2 * 3 * len(masks))
            self.assertEqual({r["sample_id"] for r in rows}, {"s1", "s2"})
            text = out_html.read_text(encoding="utf-8")
            self.assertIn("s1", text)
            self.assertIn("s2", text)


if __name__ == "__main__":
    unittest.main()
