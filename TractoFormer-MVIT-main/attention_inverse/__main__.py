"""Back-project pooling rollout or legacy CLS maps to original streamlines."""
import argparse
import json
from pathlib import Path

import numpy as np

from .mapping import load_subject, select
from .pooling import FORMAT, SIZES, select_pooling
from .vtk_io import read_lines, write_lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("subject", type=Path, help="Subject directory produced by embed.py")
    parser.add_argument("maps", type=Path, help="Pooling archive or legacy [3,D,D] map")
    parser.add_argument("output", type=Path, help="New directory")
    parser.add_argument("--view", default="da-full")
    parser.add_argument("--edge", choices=["exclude", "numpy"], default="exclude")
    parser.add_argument("--top-percent", type=float, help="Pooling only, occupied pixels (default 15)")
    parser.add_argument("--seed", type=int, help="Pooling only, tie-breaking seed (default 0)")
    parser.add_argument("--key", help="Legacy NPZ member (default cls5)")
    parser.add_argument("--order", help="Legacy map channels (default LRC)")
    parser.add_argument("--threshold", type=float, help="Legacy z threshold (default 2)")
    parser.add_argument("--tract", default="CST", help="Reference for reporting only, e.g. AF")
    parser.add_argument("--no-vtk", action="store_true", help="Compute IDs and counts only")
    args = parser.parse_args()
    out = args.output
    if out.exists():
        parser.error("Choose a new output directory")
    data = load_subject(args.subject, args.view)
    raw = np.load(args.maps, allow_pickle=False)
    pooling = False
    if isinstance(raw, np.lib.npyio.NpzFile):
        with raw as archive:
            pooling = "format" in archive and str(archive["format"]) == FORMAT
            if pooling:
                if str(archive["subject_id"]) != args.subject.name or str(archive["view"]) != args.view:
                    parser.error("Rollout belongs to another subject or view")
                raw = {d: archive[f"map{d}"] for d in SIZES}
                params = {key: archive[key].item() for key in
                          ("branch_order", "symmetric", "skip_first")}
            else:
                raw = archive[args.key or "cls5"]
    view = np.unique(data.view)
    if pooling:
        if any(x is not None for x in (args.key, args.order, args.threshold)):
            parser.error("Use --top-percent for pooling archives, not legacy map options")
        percent = 15 if args.top_percent is None else args.top_percent
        seed = 0 if args.seed is None else args.seed
        ids, pixels, image, chosen = select_pooling(data, raw, top_percent=percent,
                                                    edge=args.edge, seed=seed)
        occupied = np.unique(pixels[view][pixels[view] >= 0])
        report = dict(method=FORMAT, map_order="LRC", top_percent=percent, seed=seed,
                      occupied_pixels=len(occupied), selected_pixels=len(chosen), **params)
        extra = dict(score_lrc=image, selected_pixels=chosen, attention_score=image.ravel()[pixels[ids]])
        field = "AttentionScore"
    else:
        if args.top_percent is not None or args.seed is not None:
            parser.error("A saved single map cannot reconstruct multiscale rollout")
        order = args.order or "LRC"
        threshold = 2.0 if args.threshold is None else args.threshold
        ids, pixels, image = select(data, raw, threshold=threshold, order=order, edge=args.edge)
        report = dict(method="single_map", map_order=order, threshold=threshold)
        extra = dict(z_lrc=image, attention_z=image.ravel()[pixels[ids]])
        field = "AttentionZ"
    targets = view[data.tracts[view] == args.tract]
    hits = ids[data.tracts[ids] == args.tract]
    counts = {str(t): int((data.tracts[ids] == t).sum()) for t in np.unique(data.tracts)}
    report.update(view=args.view, grid=image.shape[-1], edge=args.edge, unique_view_lines=len(view),
                  excluded=int((pixels[view] < 0).sum()), selected=len(ids),
                  reference_tract=args.tract, reference_count=len(targets), overlap=len(hits),
                  recall=len(hits)/len(targets) if len(targets) else None,
                  precision=len(hits)/len(ids) if len(ids) else None,
                  tract_counts=dict(sorted(counts.items(), key=lambda pair: -pair[1])))
    mesh = None if args.no_vtk or not len(ids) else read_lines(data)
    out.mkdir(parents=True)
    np.savez_compressed(out / "selection.npz", ids=ids, reference_ids=targets, overlap_ids=hits,
                        pixel_lrc=pixels, **extra)
    if mesh is not None:
        for name, subset in [("selected", ids), ("overlap", hits)]:
            write_lines(out / (name + ".vtk"), mesh, data, subset, pixels, image, field=field)
    summary = json.dumps(report, indent=2, allow_nan=False)
    (out / "summary.json").write_text(summary + "\n", encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
