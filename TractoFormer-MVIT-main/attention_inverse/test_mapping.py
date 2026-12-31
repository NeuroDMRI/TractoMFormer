"""Small synthetic tests. No participant data, checkpoints or GPU required."""
import importlib.util
from pathlib import Path
import unittest

import numpy as np

from .mapping import Subject, pixel_ids, project


class MappingTests(unittest.TestCase):
    def setUp(self):
        self.subject = Subject(
            xy=np.array([[0, 0], [0, 0], [0, 0], [0, .08], [-2.64, 0]]),
            branches=np.array([0, 0, 1, 2, 0]),
            view=np.array([0, 0, 1, 2, 3, 4]),
            labels=np.arange(5), tracts=np.array(["CST", "AF", "CST", "CC", "AF"]),
            vtp=Path("unused.vtp"),
        )

    def test_coordinates_and_edges(self):
        p = pixel_ids(self.subject, 80)
        self.assertEqual(p[0], p[1])
        self.assertEqual(p[2] - p[0], 80**2)
        self.assertEqual(p[4], -1)
        self.assertEqual(pixel_ids(self.subject, 80, "numpy")[4], 79 * 80 + 32)
        with self.assertRaises(ValueError):
            pixel_ids(self.subject, 80, "unknown")

    def test_view_membership_and_repeated_draws(self):
        p = pixel_ids(self.subject, 80)
        x = project(p, self.subject.view, np.arange(5.), 80)
        self.assertAlmostEqual(float(x[0, 32, 32]), 1/3)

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
