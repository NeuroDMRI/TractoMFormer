"""Single-view held-out G2 rollout and independent pixel/streamline accounting."""
import subprocess
import sys

import numpy as np
import torch

from attention_inverse import save_pooling
from .protocol import BASE, VIEWS, digest, model_for, read, write


def load_fold(folder, pairs, k, device):
    tr = sorted(s for s, fold in pairs.folds.items() if fold != k)
    held = sorted(s for s, fold in pairs.folds.items() if fold == k)
    split = read(folder / "preflight.json")
    if split["train"] != tr or split["held"] != held:
        raise ValueError(f"Split mismatch for fold {k}")
    meta = read(folder / "done.json")
    weights = folder / "final.pt"
    if (meta["fold"] != k or digest(weights) != meta["weight_sha"]
            or digest(folder / "oof.npz") != meta["prediction_sha"]):
        raise ValueError(f"Invalid fold {k} weights or predictions")
    with np.load(folder / "oof.npz") as z:
        if list(z["held"]) != held or z["pred"].shape != (len(held), 2, VIEWS):
            raise ValueError("Incorrect prediction layout")
        full = z["full"][:, 1]
        avg = z["pred"].mean(-1)
    if not np.isfinite(full).all() or not np.isfinite(avg).all():
        raise ValueError("Nonfinite probabilities")
    net = model_for("cpu", read(folder / "means.json"))
    state = torch.load(weights, map_location="cpu", weights_only=True)
    net.load_state_dict(state, strict=True)
    return net.to(device).eval(), held, full, avg


def metrics(path):
    with np.load(path) as z:
        ref, sel = z["reference_ids"], z["ids"]
        p, chosen = z["pixel_lrc"], z["selected_pixels"]
        target = np.unique(p[ref])
        if not len(target) or target.min() < 0 or not len(chosen) or not len(sel):
            raise ValueError("Expected nonempty, in-grid CST and selection")
        if not np.array_equal(sel, np.flatnonzero(np.isin(p, chosen))):
            raise ValueError("Expected the complete full view in original line order")
        h = np.intersect1d(sel, ref).size
        k = np.intersect1d(chosen, target).size
        return dict(streamline_recall=h / len(ref), pixel_recall=k / len(target),
                    streamline_precision=h / len(sel), pixel_precision=k / len(chosen))


def evaluate(pairs, weights, subjects, output, device, vtk=False):
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for fold in range(5):
        net, held, full, avg = load_fold(weights / f"fold_{fold}", pairs, fold, device)
        for j, sid in enumerate(held):
            dest = output / "cases" / sid
            dest.mkdir(parents=True)
            xs = pairs.batch([(sid, 1, VIEWS)], device)
            archive = dest / "rollout.npz"
            pred = save_pooling(archive, net, [v[:, [2, 0, 1]] for v in xs],
                                subject_id=sid, symmetric=True, skip_first=True)
            error = abs(float(pred[0, 1]) - full[j])
            if not error < 1e-4:
                raise ValueError(f"Full G2 prediction mismatch for {sid}: {error}")
            selected = dest / "top30"
            cmd = [sys.executable, "-m", "attention_inverse", str((subjects / sid).resolve()),
                   str(archive.resolve()), str(selected.resolve()), "--top-percent", "30",
                   "--seed", sid, "--tract", "CST"]
            subprocess.run(cmd + ([] if vtk else ["--no-vtk"]), cwd=BASE,
                           check=True, stdout=subprocess.DEVNULL)
            result = metrics(selected / "selection.npz")
            result.update(subject=sid, fold=fold, full_g2_error=error,
                          accuracy_100_views=float(((avg[j] > .5) == [0, 1]).mean()))
            rows.append(result)
            print(f"Fold {fold}, completed {len(rows)}/100", flush=True)
    means = {k: float(np.mean([r[k] for r in rows])) for k in
             ("streamline_recall", "pixel_recall", "streamline_precision",
              "pixel_precision", "accuracy_100_views")}
    means["both_recall_ge_98"] = sum(min(r["streamline_recall"], r["pixel_recall"]) >= .98
                                     for r in rows)
    write(output / "results.json", {"summary": means, "subjects": rows})
    print(means)
