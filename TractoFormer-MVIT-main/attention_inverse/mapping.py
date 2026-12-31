"""Spatial convention throughout: [left, right, commissural] x native x x native y."""
from dataclasses import dataclass
from math import isqrt
from pathlib import Path

import numpy as np


def final_cls(model, size=320, *, branch_order="CLR"):
    """Read the last eval forward, returning float32 [batch, 3, size, size] in LRC."""
    import torch
    from torch.nn.functional import interpolate

    net = getattr(model, "module", model)
    if net.training or len(net.model_list) != 3 or sorted(branch_order) != list("CLR"):
        raise ValueError("Expected three eval-mode branches with a permutation of CLR")
    maps = []
    for branch in "LRC":
        block = net.model_list[branch_order.index(branch)].blocks[-1]
        attn = getattr(block.attn, "attn_lst", None)
        if attn is None or attn.ndim != 4:
            raise ValueError("Run the model first to populate attn_lst [B, heads, Q, K]")
        # CLS query, spatial keys only. Normalize each branch before interpolation.
        row = attn.detach()[:, :, 0, 1:].mean(1).cpu().double()
        side = isqrt(row.shape[1])
        if not side or side * side != row.shape[1] or not torch.isfinite(row).all():
            raise ValueError("Expected one CLS key and a finite square spatial grid")
        row = row / row.amax(1, keepdim=True).clamp_min(1e-20)
        maps.append(row.reshape(-1, 1, side, side))
    return interpolate(torch.cat(maps, dim=1), size=(size, size),
                       mode="bilinear", align_corners=False).float().numpy()


@dataclass
class Subject:
    xy: np.ndarray
    branches: np.ndarray
    view: np.ndarray
    labels: np.ndarray
    tracts: np.ndarray
    vtp: Path


def load_subject(root, view="da-full"):
    """Use the same row order and branch assignment as embedding_imaging.py."""
    import h5py

    root = Path(root)
    base = root / "tracts" / root.name
    xy = np.load(root / "embed.npy", allow_pickle=False)
    folder = root / "tractoembedding" / view
    index_path = folder / "fiber_indices.npy"
    verify_full = view == "da-full" and not index_path.exists()
    ids = np.arange(len(xy)) if verify_full else np.load(index_path, allow_pickle=False)
    with h5py.File(str(base) + ".h5", "r") as f:
        names = f["tract_name"].asstr()[:].reshape(-1)
        labels = f["tract_list"][:].reshape(-1)
    if (xy.shape != (labels.size, 2) or not labels.size or not np.isfinite(xy).all()
            or not np.all((labels >= 0) & (labels < len(names)) & (labels == np.floor(labels)))):
        raise ValueError("Inconsistent embedding rows or tract indices")
    if (ids.ndim != 1 or ids.dtype.kind not in "iu" or not ids.size
            or ids.min() < 0 or ids.max() >= len(xy)):
        raise ValueError("Invalid original line IDs in fiber_indices.npy")
    labels = labels.astype(np.int64)
    branches = np.array([0 if "left" in t else 1 if "right" in t else 2 for t in names])
    # Merge homologues only for reporting, never for selecting pixels.
    tracts = np.array([t.removeprefix("T_").removesuffix("_left").removesuffix("_right").removesuffix("_comm")
                       for t in names])
    subject = Subject(xy, branches[labels], ids, labels, tracts[labels], Path(str(base) + ".vtp"))
    if verify_full:
        # Some full-view exports omit the identity index. Never infer sampled IDs.
        import nibabel as nib

        for d in (320, 160, 80):
            file = folder / f"{root.name}-density_CLR_sz{d}.nii.gz"
            density = nib.load(file).get_fdata()
            px = pixel_ids(subject, d, edge="numpy")
            hist = np.bincount(px, minlength=3*d*d).reshape(3, d, d)
            if not np.array_equal(hist[[2, 0, 1]].transpose(1, 2, 0), density):
                raise ValueError("Missing fiber_indices.npy and full-view density mismatch")
    return subject


def pixel_ids(subject, size, edge="exclude"):
    """Flat LRC pixel per source line, -1 outside the grid. Apply view IDs separately."""
    if size not in (80, 160, 320, 640, 1280):
        raise ValueError("Unsupported embedding grid")
    coords = np.rint(subject.xy * (size / 6.4)).astype(np.int64) + size // 2 - size // 10
    if edge == "numpy":
        # Legacy embedding_imaging.py indexes arrays directly, including negative indices.
        if np.any((coords < -size) | (coords >= size)):
            raise IndexError("Coordinates outside NumPy indexing bounds")
        coords %= size
    elif edge != "exclude":
        raise ValueError("Unknown edge policy")
    valid = ((coords >= 0) & (coords < size)).all(axis=1)
    pixels = np.full(len(coords), -1, dtype=np.int64)
    pixels[valid] = np.ravel_multi_index(
        (subject.branches[valid], *coords[valid].T), (3, size, size))
    return pixels


def project(pixels, view, values, size):
    """Forward mean embedding for a single measure, retaining repeated draws."""
    valid = view[pixels[view] >= 0]
    idx = pixels[valid]
    count = np.bincount(idx, minlength=3 * size**2)
    total = np.bincount(idx, weights=values[valid], minlength=count.size)
    return (total / count.clip(1)).astype("f4").reshape(3, size, size)


def select(subject, maps, *, threshold=2.0, order="LRC", edge="exclude"):
    """Branch-wise population z scores and unique original IDs above threshold."""
    raw = np.asarray(maps, dtype=np.float64)
    if (raw.ndim != 3 or raw.shape[0] != 3 or raw.shape[1] != raw.shape[2]
            or not np.isfinite(raw).all() or sorted(order) != list("CLR")
            or not np.isfinite(threshold)):
        raise ValueError("Expected finite [3,D,D] maps, channel order and finite threshold")
    raw = raw[[order.index(b) for b in "LRC"]]
    axes = (1, 2)
    z = (raw - raw.mean(axes, keepdims=True)) / raw.std(axes, keepdims=True).clip(1e-12)
    pixels = pixel_ids(subject, raw.shape[1], edge)
    view = np.unique(subject.view)
    valid = view[pixels[view] >= 0]
    ids = valid[z.ravel()[pixels[valid]] > threshold]
    return ids, pixels, z
