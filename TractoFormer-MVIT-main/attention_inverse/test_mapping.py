"""Small synthetic tests. No participant data, checkpoints or GPU required."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

from .mapping import Subject, final_cls, pixel_ids, project, select


class MappingTests(unittest.TestCase):
    def setUp(self):
        self.subject = Subject(
            xy=np.array([[0, 0], [0, 0], [0, 0], [0, .08], [-2.64, 0]]),
            branches=np.array([0, 0, 1, 2, 0]),
            view=np.array([0, 0, 1, 2, 3, 4]),
            labels=np.arange(5), tracts=np.array(["CST", "AF", "CST", "CC", "AF"]),
            vtp=Path("unused.vtp"),
        )
        self.maps = np.zeros((3, 80, 80))
        self.maps[0, 32, 32] = 1
        self.maps[2, 32, 33] = 2

    def test_collisions_order_and_constant_branch(self):
        ids, p, z = select(self.subject, self.maps[[2, 0, 1]], order="CLR")
        np.testing.assert_array_equal(ids, [0, 1, 3])
        self.assertEqual(p[0], p[1])
        self.assertTrue((z[1] == 0).all())
        self.assertEqual(p[4], -1)
        self.assertEqual(pixel_ids(self.subject, 80, "numpy")[4], 79 * 80 + 32)
        self.assertEqual(len(select(self.subject, self.maps, threshold=z.max())[0]), 0)

    def test_view_membership_and_repeated_draws(self):
        p = pixel_ids(self.subject, 80)
        x = project(p, self.subject.view, np.arange(5.), 80)
        self.assertAlmostEqual(float(x[0, 32, 32]), 1/3)
        self.subject.view = np.array([1, 1, 2])
        np.testing.assert_array_equal(select(self.subject, self.maps)[0], [1])

    def test_bad_input(self):
        with self.assertRaises(ValueError):
            select(self.subject, self.maps, order="LLC")
        self.maps[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            select(self.subject, self.maps)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional PyTorch tests")
    def test_cls_reorders_and_averages_heads(self):
        import torch

        branches = []
        for b in range(3):
            a = torch.zeros((1, 2, 5, 5))
            a[:, 0, 0, b+1] = 1
            a[:, 1, 0, 4] = .5
            block = SimpleNamespace(attn=SimpleNamespace(attn_lst=a))
            branches.append(SimpleNamespace(blocks=[block]))
        model = SimpleNamespace(training=False, model_list=branches)
        raw = final_cls(model, 2)[0].reshape(3, 4)
        np.testing.assert_array_equal(raw.argmax(1), [1, 2, 0])
        np.testing.assert_allclose(raw[:, 3], .5)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional PyTorch tests")
    def test_conditional_group(self):
        from .intervention import conditional_set

        def predict(ids):
            return np.array([.3 if {1, 3}.issubset(ids) else .8])

        ids, restored, omitted = conditional_set(predict, [2, 3, 1, 4])
        np.testing.assert_array_equal(ids, [1, 3])
        self.assertLess(restored.mean(), .5)
        self.assertTrue((omitted > .5).all())
        with self.assertRaises(ValueError):
            conditional_set(predict, [1, 2])


if __name__ == "__main__":
    unittest.main()
