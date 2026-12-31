"""Portable eager implementation of the paired 100-epoch training protocol."""
import math

import numpy as np
import torch
from torch.nn import functional as F

from .protocol import VIEWS, digest, forward, model_for, write

BATCH = 32


def schedule(seed):
    rng = np.random.default_rng(seed)
    order = np.stack([rng.permutation(VIEWS) for _ in range(80)])
    steps = np.stack([(rng.permutation(80)[:, None]*2 + np.arange(2)).reshape(-1)
                      for _ in range(100)])
    return order, steps


def train_epoch(net, pairs, train, device, opt, epoch, order, steps):
    net.train()
    t = epoch + .5
    rate = .0002 * ((t + .1)/5 if t < 5 else .01 + .495*(1 + math.cos(math.pi*(t-5)/95)))
    for group in opt.param_groups:
        group["lr"] = rate
    labels = torch.arange(2, device=device)
    total = 0.
    for start in range(0, len(steps[epoch]), BATCH):
        opt.zero_grad(set_to_none=False)
        for pos in range(start, start+BATCH, 2):
            subject = steps[epoch, pos] // 2
            rows = [(train[subject], b, order[subject, epoch]) for b in (0, 1)]
            logits = forward(net, pairs.batch(rows, device))
            loss = F.cross_entropy(logits, labels)
            (loss * (2/BATCH)).backward()
            total += loss.detach().item()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        opt.step()
    return {"epoch": epoch+1, "lr": rate, "loss": total/len(train)}


@torch.no_grad()
def predict(net, pairs, held, device):
    net.eval()
    scores = np.empty((len(held), 2, VIEWS+1), dtype=np.float64)
    for j, sid in enumerate(held):
        for v in range(VIEWS+1):
            rows = [(sid, b, v) for b in (0, 1)]
            scores[j, :, v] = forward(net, pairs.batch(rows, device))[:, 1].cpu().numpy()
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite held-out predictions")
    return scores[:, :, :VIEWS], scores[:, :, VIEWS]


def fit(pairs, weights, fold, device):
    folder = weights / f"fold_{fold}"
    folder.mkdir(parents=True, exist_ok=False)
    train = sorted(s for s, k in pairs.folds.items() if k != fold)
    held = sorted(s for s, k in pairs.folds.items() if k == fold)
    seed = 20261226 + fold
    torch.manual_seed(seed)
    means = pairs.means(train)
    write(folder / "means.json", means.tolist())
    write(folder / "preflight.json", dict(train=train, held=held, seed=seed))
    net = model_for(device, means)
    opt = torch.optim.AdamW(net.model_list.parameters(), lr=.0002, weight_decay=.05)
    order, steps = schedule(seed)
    history = []
    for epoch in range(100):
        row = train_epoch(net, pairs, train, device, opt, epoch, order, steps)
        history.append(row)
        write(folder / "history.json", history)
        print(f"Fold {fold}", row, flush=True)
    torch.save(net.state_dict(), folder / "final.pt")
    pred, full = predict(net, pairs, held, device)
    np.savez(folder / "oof.npz", held=np.array(held), pred=pred, full=full)
    accuracy = float(((pred.mean(-1) > .5) == [0, 1]).mean())
    write(folder / "done.json", dict(fold=fold, avg={"acc": accuracy},
                                     weight_sha=digest(folder / "final.pt"),
                                     prediction_sha=digest(folder / "oof.npz")))
