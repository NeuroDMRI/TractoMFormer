"""Pooling-aware inverse tests without external data or weights."""
import importlib.util
from contextlib import redirect_stderr
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from .mapping import Subject
from .__main__ import main
from .pooling import FORMAT, SIZES, _backproject, pooling_rollout, save_pooling, select_pooling


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.data = Subject(np.array([[0., 0.], [0., 0.], [0., 0.], [0., 0.], [-4., 0.]]),
                            np.array([0, 0, 1, 2, 0]), np.array([0, 1, 1, 2, 3, 4]),
                            np.arange(5), np.array(["AF", "CC", "CST", "CC", "AF"]),
                            Path("unused.vtp"))
        self.maps = {d: np.zeros((3, d, d)) for d in SIZES}
        self.maps[320][1, 128, 128] = .5
        self.maps[160][0, 64, 64] = .4
        self.maps[80][0, 32, 32] = .3

    def test_scale_sum_collision_and_membership(self):
        ids, px, image, selected = select_pooling(self.data, self.maps, top_percent=30)
        np.testing.assert_array_equal(ids, [0, 1])
        self.assertAlmostEqual(image[0, 128, 128], .7)
        self.assertEqual(len(selected), 1)
        self.assertEqual(px[4], -1)
        self.data.view = np.array([2, 3])
        np.testing.assert_array_equal(select_pooling(self.data, self.maps)[0], [2])

    def test_ties_budget_and_invalid_scores(self):
        for d in SIZES:
            self.maps[d].fill(1.)
        a = select_pooling(self.data, self.maps, top_percent=50, seed=13)[3]
        self.assertEqual(len(a), 2)
        np.testing.assert_array_equal(a, select_pooling(self.data, self.maps, top_percent=50, seed=13)[3])
        with self.assertRaises(ValueError):
            select_pooling(self.data, self.maps, top_percent=0)
        self.maps[80][0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            select_pooling(self.data, self.maps)


class ArchiveTests(unittest.TestCase):
    def test_reject_single_or_mismatched_maps_before_loading_subject(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = [root / "single.npy", root / "single.npz", root / "wrong.npz"]
            np.save(files[0], np.zeros((3, 80, 80)))
            np.savez(files[1], scores=np.zeros((3, 80, 80)))
            np.savez(files[2], format=FORMAT, subject_id="other", view="da-full",
                     branch_order="CLR", map320=0, map160=0, map80=0)
            for file in files:
                args = ["attention_inverse", "sample", str(file), str(root / "out")]
                with patch("sys.argv", args), redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit) as exc:
                        main()
                self.assertEqual(exc.exception.code, 2)
                self.assertFalse((root / "out").exists())


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires PyTorch")
class RolloutTests(unittest.TestCase):
    def test_overlapping_windows_and_padding(self):
        import torch
        op = torch.nn.MaxPool2d(3, 2, 1)
        x = torch.tensor([.2, .4, .0, .0, .4], dtype=torch.float64)
        r = _backproject(x, op, 3)
        np.testing.assert_allclose(r, [.2, .1, .1, 0, .1, .2, .1, 0, .1, .1])
        with self.assertRaises(ValueError):
            _backproject(x, None, 3)

    def test_duplicate_input_rejected(self):
        import torch
        model = SimpleNamespace(training=False, model_list=[None]*3)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            pooling_rollout(model, [torch.zeros(1, 3, 1, d, d) for d in SIZES])

    def test_both_depths_and_anatomical_order(self):
        import torch
        from torch import nn

        class Block(nn.Module):
            def __init__(self, size, down, focus):
                super().__init__()
                self.pool_skip = nn.MaxPool2d(2) if down else None
                n = (size//2 if down else size)**2 + 1
                a = torch.zeros(1, 1, n, size**2+1)
                a[:, :, :, focus] = 1.
                self.attn = SimpleNamespace(attn_lst=a, pool_v=None,
                                            pool_q=self.pool_skip, residual_pooling=True)

            def forward(self, x):
                return x[:, :self.attn.attn_lst.shape[2]]

        class Branch(nn.Module):
            def __init__(self, depth, focus):
                super().__init__()
                self.cls_embed_on = True
                self.patch_embed = SimpleNamespace(proj=nn.Conv2d(1, 2, 40, 40))
                dims = [8, 8, 4, 4, 2, 2, 1]
                self.blocks = nn.ModuleList([Block(d, i % 2, min(focus, d*d))
                                             for i, d in enumerate(dims[:depth])])

            def forward(self, xs):
                x = torch.ones(1, 65, 2)
                for i, b in enumerate(self.blocks):
                    if i in (2, 4):
                        x = torch.cat((x, x[:, :, :2]), -1)
                    x = b(x)
                return xs[0].mean()

        class Fusion(nn.Module):
            def forward(self, xs):
                return torch.stack([m(x) for m, x in zip(self.model_list, xs)])

        xs = [torch.arange(3.).view(1, 3, 1, 1, 1).expand(1, 3, 1, d, d) for d in SIZES]
        for depth in (5, 7):
            net = Fusion()
            net.model_list = nn.ModuleList([Branch(depth, i) for i in (1, 2, 3)])
            net.eval()
            y, maps = pooling_rollout(net, xs)
            np.testing.assert_array_equal(y.numpy(), [0, 1, 2])
            self.assertEqual(np.argmax(maps[320][2]), 0)
            self.assertFalse(np.array_equal(maps[320][0], maps[320][1]))
            self.assertEqual(set(maps), set(SIZES))
            for d in SIZES:
                self.assertEqual(maps[d].shape, (3, d, d))
                self.assertTrue(np.isfinite(maps[d]).all())
            with TemporaryDirectory() as tmp:
                path = Path(tmp) / "rollout.npz"
                save_pooling(path, net, xs, subject_id="sample", branch_order="LRC")
                with np.load(path) as archive:
                    self.assertEqual(str(archive["branch_order"]), "LRC")
                    for d in SIZES:
                        np.testing.assert_allclose(archive[f"map{d}"], maps[d][[2, 0, 1]])
