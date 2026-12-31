"""Single-view pooling-aware attention rollout for three-branch TractoMFormer."""
from math import isqrt, ceil
from itertools import combinations

import numpy as np

from .mapping import pixel_ids

SIZES = (320, 160, 80)
FORMAT = "tractomformer.pooling.v1"


def load_clr_scales(root, view="da-full", *, modalities=("FA1", "density", "trace1")):
    """Read native CLR planes without augmentation or normalization, on CPU."""
    from pathlib import Path
    import nibabel as nib
    import torch

    root = Path(root)
    folder = root / "tractoembedding" / view
    out = []
    for d in SIZES:
        inputs = []
        for name in modalities:
            path = folder / f"{root.name}-{name}_CLR_sz{d}.nii.gz"
            x = nib.load(path).get_fdata(dtype=np.float32)
            if x.ndim != 3 or x.shape[:2] != (d, d) or x.shape[2] < 3:
                raise ValueError(f"Expected at least three anatomical planes in {path}")
            inputs.append(x[:, :, :3])
        data = np.stack(inputs).transpose(3, 0, 1, 2).copy()
        out.append(torch.from_numpy(data).unsqueeze(0))
    return out


def _backproject(weights, op, size):
    """Uniform distribution over valid receptive fields, leaving CLS untouched."""
    import torch
    from torch.nn.modules.utils import _pair

    if op is None:
        if weights.numel() != 1 + size**2:
            raise ValueError("Token grid changed without a pooling operator")
        return weights
    side = isqrt(weights.numel() - 1)
    if side**2 != weights.numel() - 1 or getattr(op, "ceil_mode", False):
        raise ValueError("Expected square tokens and floor-mode pooling")
    axes = []
    for kernel, stride, pad, dilation in zip(*[
        _pair(getattr(op, key, 1)) for key in ("kernel_size", "stride", "padding", "dilation")
    ]):
        if (size + 2*pad - dilation*(kernel-1) - 1)//stride + 1 != side:
            raise ValueError("Pooling geometry does not match the recorded attention")
        offsets = torch.arange(size) - (torch.arange(side)[:, None]*stride - pad)
        mask = ((offsets >= 0) & (offsets < kernel*dilation) & (offsets % dilation == 0)).double()
        if not mask.any(1).all():
            raise ValueError("Empty pooling window")
        axes.append(mask / mask.sum(1, keepdim=True))
    spatial = axes[0].T @ weights[1:].reshape(side, side) @ axes[1]
    return torch.cat([weights[:1], spatial.flatten()])


def _branch_maps(branch, shapes, skip_first):
    import torch

    blocks = branch.blocks
    proj = branch.patch_embed.proj
    r = torch.zeros(blocks[-1].attn.attn_lst.shape[-2], dtype=torch.float64)
    r[0] = 1
    paths = {}
    for i in reversed(range(len(blocks))):
        block = blocks[i]
        att = block.attn
        tokens, width = shapes[i]
        side = isqrt(tokens - 1)
        if side**2 + 1 != tokens:
            raise ValueError("Each input grid needs a CLS token and square spatial grid")
        a = att.attn_lst[0].detach().float().mean(0).cpu()
        total = a.sum(1, keepdim=True)
        if a.shape[0] != len(r) or (a < 0).any() or not torch.allclose(
                total, torch.ones_like(total), atol=0.005, rtol=0):
            raise ValueError("Expected post-softmax attention in evaluation mode")
        a = (a / total).double()
        if i == 0 and skip_first:
            a.zero_()
        # Equal path weights for attention, skip and (spatial only) query residual.
        query = torch.full_like(r, float(att.residual_pooling))
        query[0] = 0
        w = r / (1 + query + a.sum(1))
        r = (_backproject(w @ a, att.pool_v, side)
             + _backproject(w, block.pool_skip, side)
             + _backproject(w * query, att.pool_q, side))
        # mvit_model.MViT appends one patch embedding after blocks 1 and 3.
        if i in (2, 4):
            if width <= proj.out_channels:
                raise ValueError("Missing multiscale channel concatenation")
            new = r * (proj.out_channels / width)
            paths[SIZES[i//2]] = new
            r = r - new
    paths[320] = r
    maps = {d: _backproject(paths[d], proj, d)[1:].reshape(d, d).numpy() for d in SIZES}
    mass = sum(x.sum() for x in maps.values()) + sum(float(x[0]) for x in paths.values())
    if not np.isclose(mass, 1., rtol=0, atol=1e-7):
        raise RuntimeError("Rollout mass was not conserved")
    return maps


def pooling_rollout(model, scales, *, branch_order="CLR", symmetric=False, skip_first=False):
    """Return (unchanged prediction, {size: LRC maps}) for one subject/view.

    scales contains three [1,3,modalities,D,D] tensors in the trained model's
    anatomical order. The inputs must already have the training preprocessing.
    """
    import torch

    net = getattr(model, "module", model)
    if net.training or len(net.model_list) != 3 or sorted(branch_order) != list("CLR"):
        raise ValueError("Expected three eval-mode branches and a permutation of CLR")
    if len(scales) != 3:
        raise ValueError("Expected three scales, 320, 160 and 80")
    for d, x in zip(SIZES, scales):
        if x.ndim != 5 or x.shape[:2] != (1, 3) or x.shape[-2:] != (d, d):
            raise ValueError(f"Expected [1,3,modalities,{d},{d}]")
        if not torch.isfinite(x).all():
            raise ValueError("Nonfinite input")
        if any(torch.equal(x[:, i], x[:, j]) for i, j in combinations(range(3), 2)):
            raise ValueError(f"Duplicate anatomical planes at {d}. Check the loader and checkpoint.")
    shapes = [{} for _ in range(3)]

    def capture(store, i):
        def record(module, args):
            store[i] = tuple(args[0].shape[1:])
        return record

    handles = []
    with torch.no_grad():
        try:
            for j, branch in enumerate(net.model_list):
                if len(branch.blocks) not in (5, 7) or not branch.cls_embed_on:
                    raise ValueError("Expected a 5- or 7-block multiscale MViT with CLS")
                for i, block in enumerate(branch.blocks):
                    handles.append(block.register_forward_pre_hook(capture(shapes[j], i)))
            prediction = net([[x[:, j] for x in scales] for j in range(3)])
        finally:
            for hook in handles:
                hook.remove()
        maps = [_branch_maps(branch, shape, skip_first)
                for branch, shape in zip(net.model_list, shapes)]
    out = {}
    for d in SIZES:
        grid = np.stack([maps[branch_order.index(b)][d] for b in "LRC"])
        if symmetric:
            grid[:2] = grid[:2].mean(0)
        out[d] = grid
    return prediction, out


def save_pooling(path, model, scales, *, subject_id, view="da-full", branch_order="CLR",
                 symmetric=False, skip_first=False):
    """Save native maps with view metadata. Return the classifier output."""
    pred, maps = pooling_rollout(model, scales, branch_order=branch_order,
                                 symmetric=symmetric, skip_first=skip_first)
    with open(path, "xb") as stream:
        np.savez_compressed(stream, format=FORMAT, subject_id=str(subject_id), view=view,
                            branch_order=branch_order, symmetric=symmetric, skip_first=skip_first,
                            **{f"map{d}": maps[d] for d in SIZES})
    return pred


def select_pooling(subject, maps, *, top_percent=15, edge="exclude", seed=0):
    """Rank occupied 320 pixels using all scales. Return all original lines in them."""
    if not 0 < top_percent <= 100:
        raise ValueError("top_percent must be in (0, 100]")
    pixels = pixel_ids(subject, 320, edge)
    view = np.unique(subject.view)
    valid = view[pixels[view] >= 0]
    if not len(valid):
        raise ValueError("No in-grid streamlines")
    scores = np.zeros(len(valid), np.float64)
    for d in SIZES:
        grid = maps[d]
        if grid.shape != (3, d, d) or not np.isfinite(grid).all() or (grid < 0).any():
            raise ValueError(f"Invalid LRC map for scale {d}")
        ids = pixels[valid] if d == 320 else pixel_ids(subject, d, edge)[valid]
        ok = ids >= 0
        scores[ok] += grid.ravel()[ids[ok]]
    occupied, index, counts = np.unique(pixels[valid], return_inverse=True, return_counts=True)
    means = np.bincount(index, weights=scores) / counts
    if not np.isfinite(means).all() or means.max() <= 0:
        raise ValueError("No attention on occupied pixels")
    k = ceil(len(means)*top_percent/100)
    # Resolve threshold ties independently of anatomical labels and array order.
    perm = np.random.default_rng(seed).permutation(len(means))
    chosen = perm[np.argsort(-means[perm], kind="stable")[:k]]
    keep = np.zeros(len(means), dtype=bool)
    keep[chosen] = True
    image = np.zeros(3*320**2)
    image[occupied] = means
    return valid[keep[index]], pixels, image.reshape(3, 320, 320), occupied[chosen]
