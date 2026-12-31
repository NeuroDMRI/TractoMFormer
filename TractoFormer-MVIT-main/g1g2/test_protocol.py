"""Small CPU checks, without private data or trained weights."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import nibabel as nib
import numpy as np
import torch

from attention_inverse.mapping import Subject
from mvit.datasets.tractoembedding import Tractoembedding
from mvit.config.defaults import get_cfg

from .protocol import SIZES, augment, forward, synthesize, validate_folds
from .train import schedule


class ProtocolTests(unittest.TestCase):
    def test_clr_planes_and_channels(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, TRACTO_ROOT=tmp):
            root = Path(tmp)
            p = root / "007" / "tractoembedding" / "da-full"
            p.mkdir(parents=True)
            csv = root / "fold.csv"
            csv.write_text("SUB_ID,DX_GROUP,fold\n007,2,0\n")
            cfg = get_cfg()
            cfg.DATA.PATH_TO_DATA_DIR = str(csv)
            cfg.DATA_NUM = 3
            for i, name in enumerate(("FA1", "density", "trace1")):
                for d in SIZES:
                    x = np.zeros((d, d, 3), "f4") + np.arange(3, dtype="f4") + i*10
                    nib.save(nib.Nifti1Image(x, np.eye(4)), p / f"007-{name}_CLR_sz{d}.nii.gz")
            for channels in (1, 3):
                cfg.MODEL.IN_CHANS = channels
                views, label = Tractoembedding(cfg, "val")[0]
                self.assertEqual(label, 1)
                for i, branch in enumerate(views[0]):
                    for d, image in zip(SIZES, branch):
                        self.assertEqual(tuple(image.shape), (channels, d, d))
                        self.assertEqual(image[:, 0, 0].tolist(), [i + 10*j for j in range(channels)])

    def test_paired_synthesis(self):
        # One mixed pixel, one right CST and one unaffected commissural line.
        data = Subject(np.zeros((4, 2)), np.array([0, 0, 1, 2]), np.arange(4),
                       np.arange(4), np.array(["CST", "AF", "CST", "CC"]), Path("unused"))
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "data"
            synthesize(data, np.array([.6, .4, .8, .3], "f4"), 12, p)
            for d in SIZES:
                x = np.load(p / f"{d}val.npy")
                np.testing.assert_allclose(x[-1], [[.5, .8, .3], [.35, .4, .3]])
                np.testing.assert_array_equal(x[:, 0, 2], x[:, 1, 2])

    def test_paired_schedule(self):
        order, steps = schedule(20261226)
        self.assertTrue(np.all(np.sort(order, axis=1) == np.arange(100)))
        self.assertTrue(np.all(np.sort(steps, axis=1) == np.arange(160)))
        self.assertTrue(np.all(steps[:, ::2] + 1 == steps[:, 1::2]))
        with self.assertRaises(ValueError):
            validate_folds({str(i): 0 for i in range(100)})

    def test_augmentation_and_order(self):
        inputs = [torch.ones(2, 3, 1, d, d) * .5 for d in SIZES]
        for x in inputs:
            x[:, 0] = 0.
        y = augment(inputs, torch.zeros(3, 3))
        for v in y:
            self.assertFalse(v[:, 0].any())
            self.assertTrue(torch.equal(v[..., ::v.size(-1)//20, ::v.size(-1)//20],
                                        y[-1][..., ::4, ::4]))
        net = torch.nn.Identity().eval()
        ordered = forward(net, inputs)
        for i, b in enumerate((2, 0, 1)):
            self.assertTrue(torch.equal(ordered[i][0], inputs[0][:, b]))


if __name__ == "__main__":
    unittest.main()
