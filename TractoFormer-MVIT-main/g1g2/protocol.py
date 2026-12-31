"""Paired, noise-free bilateral CST benchmark. Cache order LRC, network order CLR."""
import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from attention_inverse import load_subject, pixel_ids
from mvit.config.defaults import get_cfg
from mvit.models import build_model

SIZES = (320, 160, 80)
VIEWS = 100  # also the zero-based index of the final full view
BASE = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text())


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_folds(folds):
    if (len(folds) != 100 or any(not s.isascii() or not s.isdigit() for s in folds)
            or any(list(folds.values()).count(k) != 20 for k in range(5))):
        raise ValueError("Expected 100 numeric subject IDs, 20 per fold (0..4)")
    return folds


def synthesize(subject, fa1, seed_id, dest):
    """Perturb individual lines before averaging, including mixed-tract pixels."""
    cst = subject.tracts == "CST"
    n = len(cst)
    if (fa1.shape != (n,) or not np.all((fa1 > 0) & (fa1 <= 1))
            or not np.issubdtype(fa1.dtype, np.floating)
            or not np.array_equal(np.sort(subject.view), np.arange(n))
            or set(subject.branches[cst]) != {0, 1}):
        raise ValueError("Expected aligned full-view FA1 and bilateral CST labels")
    g2 = fa1.copy()
    g2[cst] *= np.float32(.5)
    grids = {}
    dest.mkdir(parents=True, exist_ok=False)
    for d in SIZES:
        p = pixel_ids(subject, d)
        if np.any(p[cst] < 0):
            raise ValueError("An out-of-grid CST line would bias recall")
        pos, inverse = np.unique(p, return_inverse=True)
        valid = pos >= 0
        np.save(dest / f"{d}p.npy", pos[valid])
        grids[d] = inverse.ravel(), valid, np.empty((VIEWS + 1, 2, valid.sum()), "f4")
    rng = np.random.default_rng(np.random.SeedSequence([20261225, int(seed_id)]))
    for j in range(VIEWS + 1):
        keep = np.ones(n, bool)
        if j < VIEWS:
            keep[rng.choice(n, n - int(.8 * n), replace=False)] = False
        for inverse, valid, values in grids.values():
            idx = inverse[keep]
            count = np.bincount(idx, minlength=len(valid)).clip(1)
            for condition, x in enumerate((fa1, g2)):
                sums = np.bincount(idx, weights=x[keep], minlength=len(valid))
                values[j, condition] = (sums / count)[valid]
    for d, (_, _, values) in grids.items():
        np.save(dest / f"{d}val.npy", values)


def prepare(cache, subjects, fa_dir, folds):
    validate_folds(folds)
    cache.mkdir(parents=True, exist_ok=False)
    for sid in sorted(folds):
        fa = np.load(fa_dir / (sid + ".npy"), allow_pickle=False)
        synthesize(load_subject(subjects / sid), fa, sid, cache / "data" / sid)
    write(cache / "ready.json", {"fold": folds, "change": .5, "noise_std": 0})


class Pairs:
    def __init__(self, cache):
        self.root = cache / "data"
        meta = read(cache / "ready.json")
        if meta["change"] != .5 or meta["noise_std"] != 0:
            raise ValueError("Expected the paired FA1 -50% cache without added noise")
        self.folds = validate_folds(meta["fold"])

    @lru_cache(maxsize=300)
    def arrays(self, sid, d):
        folder = self.root / sid
        p = np.load(folder / f"{d}p.npy")
        x = np.load(folder / f"{d}val.npy", mmap_mode="r")
        if (x.shape != (VIEWS + 1, 2, len(p)) or p.ndim != 1
                or not np.all((p >= 0) & (p < 3*d*d)) or not np.all(p[1:] > p[:-1])):
            raise ValueError(f"Invalid paired cache for {sid}, size {d}")
        return p, x

    def batch(self, rows, device):
        result = []
        for d in SIZES:
            a = np.zeros((len(rows), 3*d*d), "f4")
            for i, (sid, condition, view) in enumerate(rows):
                p, values = self.arrays(sid, d)
                a[i, p] = values[view, condition]
            result.append(torch.from_numpy(a.reshape(-1, 3, 1, d, d)).to(device))
        return result

    def means(self, train):
        count = np.zeros((3, 3))
        total = np.zeros_like(count)
        for sid in train:
            for i, d in enumerate(SIZES):
                p, x = self.arrays(sid, d)
                for b in range(3):
                    vals = x[VIEWS][:, p // (d*d) == b]
                    count[b, i] += vals.size
                    total[b, i] += vals.astype("f8").sum()
        if not count.all():
            raise ValueError("Missing training branch")
        return total / count


def model_for(device, means):
    cfg = get_cfg()
    cfg.merge_from_file(str(BASE / "configs/MVITv2_mri.yaml"))
    cfg.DATA_NUM, cfg.DATA_MODE, cfg.NUM_GPUS = 3, "fusion", 0
    cfg.MODEL.IN_CHANS, cfg.MODEL.DROPOUT_RATE = 1, 0.
    m = cfg.MVIT
    m.DEPTH, m.EMBED_DIM, m.DROPPATH_RATE = 5, 16, 0.
    for key in ("DIM_MUL", "HEAD_MUL", "POOL_Q_STRIDE"):
        setattr(m, key, [v for v in getattr(m, key) if v[0] < m.DEPTH])
    m.PATCH_STRIDE, m.PATCH_KERNEL, m.PATCH_PADDING = [4, 4], [4, 4], [0, 0]
    net = build_model(cfg)
    net.register_buffer("means", torch.as_tensor(means, dtype=torch.float32))
    return net.to(device)


def augment(xs, means):
    """One gain and erasing mask per example/branch shared across resolutions."""
    x = [v[:, :, 0] for v in xs]
    n, device = len(x[0]), x[0].device
    scale = .95 + .10 * torch.rand(n, 3, 1, 1, device=device)
    keep = (torch.rand(n, 3, 20, 20, device=device) >= .10).float()
    result = []
    for j, v in enumerate(x):
        mask = F.interpolate(keep, size=v.shape[-2:], mode="nearest")
        mu = means[:, j][None, :, None, None]
        scaled = (v * scale).clamp_max(1.)
        result.append(((v > 0).float() * (mu + mask * (scaled - mu)))[:, :, None])
    return result


def forward(net, xs):
    if net.training:
        xs = augment(xs, net.means)
    return net([[v[:, b] for v in xs] for b in (2, 0, 1)])
