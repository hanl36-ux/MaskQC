import json
import unittest
from unittest.mock import Mock, patch
import numpy as np

from methods.dinov2 import deep, research, weights


class TestDeepCriteria(unittest.TestCase):
    def setUp(self):
        self.a = np.zeros((40, 60), np.int32)
        self.a[7:25, 9:38] = 2
        self.b = np.roll(self.a, 10, axis=1)

    def test_lower_tie_never_starts_check(self):
        check = Mock(side_effect=AssertionError("unexpected check"))
        row = deep.decision([0.9, 0.5, 0.5], [1, 2, 3], compare_fn=check)
        self.assertIsNone(row["confidence"])
        self.assertEqual(row["status"], "clear")
        check.assert_not_called()

    def test_competitors_and_tied_leaders(self):
        fn = Mock(return_value="similar")
        row = deep.decision([0.9, 0.81, 0.80], [1, 2, 3], rates={"similar": 0.77}, compare_fn=fn)
        self.assertEqual(row["confidence"], 0.77)
        self.assertEqual(fn.call_count, 2)
        row = deep.decision([0.9, 0.9, 0.82], [1, 2, 3], compare_fn=fn)
        self.assertEqual(len(row["comparison"]), 3)
        self.assertEqual(row["best"], [0, 1])

    def test_structural_error_and_identity(self):
        self.assertEqual(deep.equivalence(self.a, self.a), "equivalent")
        self.assertEqual(deep.equivalence(self.a, self.b), "different")
        c = self.a.copy()
        c[0, 0] = 5
        self.assertEqual(deep.equivalence(self.a, c), "different")

    def test_rank_permutation_and_ties(self):
        x = np.random.default_rng(0).normal(size=(2, 3, 8))
        order = [1, 2, 0]
        np.testing.assert_allclose(deep.joint(x)[:, order], deep.joint(x[:, order]))
        s = np.array([[1.0, 1.0, 0.0]])
        q = np.array([[0.9, 0.8, 0.7]])
        self.assertEqual(research.credit(s, q)[0][0], 0.5)
        self.assertEqual(len(list(research.subsets())), 255)

    def test_semantic_ids_and_order(self):
        rng = np.random.default_rng(3)
        f = deep._unit(rng.normal(size=(12, 10, 15, 384)).astype("f"))
        attention = (1 - np.eye(150, dtype="f")) / 149
        with patch.object(deep, "tokens", return_value=(f, attention)) as encode:
            result = deep.assess(self.a, [self.a, self.b])
            encode.assert_called_once()
            self.assertEqual(len(result["records"][0]["features"]), 8)
            self.assertEqual(len(result["records"][0]["layers"]), 12)
            again = deep.assess(self.a, [self.b, self.a * 3])
            np.testing.assert_allclose(again["scores"][::-1], result["scores"])
            json.dumps(result["decision"], allow_nan=False)
            with self.assertRaises(ValueError):
                deep.assess(self.a, [self.a, self.a * 0])

    @unittest.skipUnless(
        (weights.directory() / "model.safetensors").exists(), "offline weights missing"
    )
    def test_real_attention_and_grid(self):
        f, a = deep.tokens(self.a.astype("f") / 2, 12)
        self.assertEqual(f.shape, (12, 8, 12, 384))
        np.testing.assert_allclose(a.sum(1), 1, atol=2e-6)
        self.assertTrue(np.all(a.diagonal() == 0))
        self.assertTrue(np.all(a >= 0))
        result, _ = deep.Evidence(f, a, self.a.shape).describe(self.a)
        json.dumps(result, allow_nan=False)


class TestDeployment(unittest.TestCase):
    def test_tree_permutation_without_truth(self):
        from methods.dinov2.deploy import predict

        z = np.array([[[1.0], [3.0], [2.0]]])
        package = {"trees": [[[1, -1, -1], [2, -1, -1], [0, -2, -2], [1.5, -2, -2], [0, 0.2, 0.8]]]}
        p = predict(package, {60: z})
        np.testing.assert_allclose(p, [[0.2, 0.8, 0.8]])
        np.testing.assert_allclose(p[:, ::-1], predict(package, {60: z[:, ::-1]}))
