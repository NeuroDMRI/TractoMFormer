"""Optional post-hoc FA1 restoration tests. The mapping CLI does not use these."""
import numpy as np
import torch

from .mapping import pixel_ids


class FA1Replay:
    """Replay a frozen FA1-only FusionModel on fixed binary inclusion masks."""

    def __init__(self, model, subject, changed, original, keep, *, edge="exclude", batch=4):
        self.net = getattr(model, "module", model)
        if self.net.training or len(self.net.model_list) != 3 or batch < 1:
            raise ValueError("Use a three-branch eval-mode model and positive batch size")
        self.device = next(self.net.parameters()).device
        self.batch = batch
        self.keep = np.asarray(keep)
        self.subject = subject
        n = len(subject.xy)
        if (self.keep.dtype != bool or self.keep.ndim != 2 or self.keep.shape[1] != n
                or not len(self.keep) or not self.keep.any(axis=1).all()):
            raise ValueError("Expected nonempty boolean [views, original lines] masks")
        changed, original = np.asarray(changed), np.asarray(original)
        if any(x.shape != (n,) or not np.isfinite(x).all() for x in (changed, original)):
            raise ValueError("Expected one finite FA1 value per original line")
        self.delta = original.astype("f8") - changed
        self.grids = []
        for size in (320, 160, 80):
            p = pixel_ids(subject, size, edge)
            shape = (len(self.keep), 3 * size**2)
            total, count = np.zeros(shape), np.ones(shape, dtype="i4")
            for j, mask in enumerate(self.keep):
                use = mask & (p >= 0)
                total[j] = np.bincount(p[use], weights=changed[use], minlength=shape[1])
                count[j] = np.bincount(p[use], minlength=shape[1]).clip(1)
            self.grids.append((size, p, total, count))
        self.baseline = np.stack([self._branch(b, np.empty(0, int)) for b in range(3)])

    def _ids(self, ids):
        ids = np.asarray(ids)
        if ids.ndim != 1 or (ids.size and (ids.dtype.kind not in "iu" or
                ids.min() < 0 or ids.max() >= len(self.delta))):
            raise ValueError("Expected original line IDs")
        return np.unique(ids.astype(np.int64))

    def _inputs(self, b, rows, ids):
        for size, p, total, count in self.grids:
            start = b * size**2
            sl = slice(start, start + size**2)
            values = total[rows, sl].copy()
            selected = ids[p[ids] >= 0]
            for k, j in enumerate(rows):
                active = selected[self.keep[j, selected]]
                np.add.at(values[k], p[active] - start, self.delta[active])
            x = (values / count[rows, sl]).astype("f4").reshape(-1, 1, size, size)
            yield torch.from_numpy(x).to(self.device)

    def _forward(self, b, xs):
        # Stored pixels are LRC, model branches are CLR.
        return self.net.model_list[(1, 2, 0)[b]](list(xs))[:, 1]

    @torch.no_grad()
    def _branch(self, b, ids):
        scores = []
        for start in range(0, len(self.keep), self.batch):
            rows = np.arange(start, min(start + self.batch, len(self.keep)))
            scores.append(self._forward(b, self._inputs(b, rows, ids)).cpu().double().numpy())
        y = np.concatenate(scores)
        if not np.all((y >= 0) & (y <= 1)):
            raise ValueError("Expected eval-mode G2 probabilities")
        return y

    def predict(self, restore=()):
        """One P(G2) per view. Restore only the specified FA1 values."""
        ids = self._ids(restore)
        scores = self.baseline.copy()
        for b in range(3):
            subset = ids[self.subject.branches[ids] == b]
            if len(subset):
                scores[b] = self._branch(b, subset)
        return scores.mean(axis=0)

    @torch.enable_grad()
    def rank(self, candidates, views):
        """Propose a search order using the first-order predicted drop in P(G2)."""
        ids = self._ids(candidates)
        if not 0 < views <= len(self.keep):
            raise ValueError("Invalid number of ranking views")
        scores = np.zeros_like(self.delta)
        for b in range(3):
            subset = ids[self.subject.branches[ids] == b]
            if not len(subset):
                continue
            for start in range(0, views, 2):
                rows = np.arange(start, min(start + 2, views))
                xs = [x.requires_grad_() for x in self._inputs(b, rows, np.empty(0, int))]
                grads = torch.autograd.grad(self._forward(b, xs).sum(), xs)
                for grad, (size, p, _, count) in zip(grads, self.grids):
                    valid = subset[p[subset] >= 0]
                    g = grad.cpu().numpy().reshape(len(rows), -1)[:, p[valid] - b * size**2]
                    scale = self.keep[np.ix_(rows, valid)] * self.delta[valid]
                    scores[valid] -= (g * scale / count[np.ix_(rows, p[valid])]).sum(0) / (3 * views)
        return ids[np.argsort(-scores[ids])]


def conditional_set(predict, ranked_ids, threshold=0.5):
    """Find a flipping prefix and prune until no single removal preserves the flip.

    Returns sorted source IDs, restored view scores, and one leave-one-out row per ID.
    The prefix search is heuristic. It does not establish a global minimum.
    """
    ranked = np.asarray(ranked_ids)
    if ranked.ndim != 1 or not len(ranked) or len(np.unique(ranked)) != len(ranked):
        raise ValueError("Supply a nonempty ranking of distinct candidate IDs")

    def evaluate(ids):
        y = np.asarray(predict(ids))
        if y.ndim != 1 or not len(y) or not np.isfinite(y).all():
            raise ValueError("Expected finite probabilities per view")
        return y

    if evaluate(ranked[:0]).mean() <= threshold:
        raise ValueError("The baseline does not predict G2")
    low, high = 0, min(32, len(ranked))
    while evaluate(ranked[:high]).mean() > threshold:
        if high == len(ranked):
            raise ValueError("No flip found among the tested prefixes")
        low, high = high, min(2 * high, len(ranked))
    while high - low > 1:
        mid = (low + high) // 2
        if evaluate(ranked[:mid]).mean() <= threshold:
            high = mid
        else:
            low = mid
    chosen = ranked[:high]
    while True:
        before = len(chosen)
        omitted = {}
        for i in chosen[::-1]:
            trial = chosen[chosen != i]
            y = evaluate(trial)
            if y.mean() <= threshold:
                chosen = trial
            else:
                omitted[i] = y
        if len(chosen) == before:
            chosen = np.sort(chosen)
            return chosen, evaluate(chosen), np.stack([omitted[i] for i in chosen])
