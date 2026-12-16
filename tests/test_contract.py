import unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
from loader import demo
from pipeline import METHODS, run_pipeline, validate


def example(image, masks, metadata):
    # Test fixture only. The synthetic image is a perfect binary target.
    return dict(method="traditional", available=True,
                scores=[float((image == m).mean()) for m in masks],
                heatmaps=[(image != m).astype(np.float32) for m in masks], details={})


class Contract(unittest.TestCase):
    def test_all_plugins(self):
        for volume in (False, True):
            data = demo(volume)
            results = run_pipeline(*data)
            self.assertEqual(tuple(results), METHODS)
            for result in results.values():
                self.assertNotIn("error", result, result)
                if result["available"]:
                    self.assertEqual(len(result["ranking"]), 3)

    def test_ranking_and_isolation(self):
        for volume in (False, True):
            with patch("pipeline.importlib.import_module", side_effect=[
                    SimpleNamespace(evaluate=example), ImportError("optional"),
                    SimpleNamespace(evaluate=lambda *a: {})]):
                r = run_pipeline(*demo(volume))
            self.assertEqual(r["traditional"]["ranking"], ["B","A","C"])
            self.assertIn("error", r["dinov2"])
            self.assertIn("error", r["learned"])

    def test_invalid_outputs(self):
        data = demo()
        r = example(*data)
        for scores in ([1], [0,1,np.nan], [0,1,2], [-1,0,1]):
            with self.assertRaises(ValueError):
                validate(dict(r, scores=scores), "traditional", data[0], 3)
        with self.assertRaises(ValueError):
            validate(dict(r, heatmaps=[data[0][:2],None,None]), "traditional", data[0], 3)

    def test_multiclass(self):
        image, masks, meta = demo()
        masks[0] *= 4
        meta["mask_type"] = "semantic"
        for r in run_pipeline(image, masks, meta).values():
            self.assertNotIn("error", r, r)
        self.assertEqual(masks[0].max(), 4)

    def test_immutable(self):
        def bad(image, masks, meta):
            masks[0][:] = 1
        data = demo()
        before = data[1][0].copy()
        with patch("pipeline.importlib.import_module", return_value=SimpleNamespace(evaluate=bad)):
            self.assertIn("error", run_pipeline(*data)["traditional"])
        np.testing.assert_array_equal(before, data[1][0])

    def test_mismatch(self):
        image, masks, meta = demo()
        masks[0] = masks[0][:3]
        with self.assertRaises(ValueError):
            run_pipeline(image, masks, meta)
