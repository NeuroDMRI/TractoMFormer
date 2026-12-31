"""Back-project a saved pooling rollout to original streamlines."""
import argparse
import json
from pathlib import Path

import numpy as np

from .mapping import load_subject
from .pooling import FORMAT, SIZES, select_pooling
from .vtk_io import read_lines, write_lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("subject", type=Path, help="Subject directory produced by embed.py")
    parser.add_argument("maps", type=Path, help="Three-scale NPZ saved by save_pooling")
    parser.add_argument("output", type=Path, help="New directory")
    parser.add_argument("--view", default="da-full")
    parser.add_argument("--edge", choices=["exclude", "numpy"], default="exclude")
    parser.add_argument("--top-percent", type=float, default=15, help="Percent of occupied pixels (default 15)")
    parser.add_argument("--seed", type=int, default=0, help="Tie-breaking seed (default 0)")
    parser.add_argument("--tract", default="CST", help="Reference for reporting only, e.g. AF")
    parser.add_argument("--no-vtk", action="store_true", help="Compute IDs and counts only")
    args = parser.parse_args()
    out = args.output
    if out.exists():
        parser.error("Choose a new output directory")
    if not 0 < args.top_percent <= 100 or args.seed < 0:
        parser.error("Use a percentage in (0, 100] and a nonnegative seed")
    archive = np.load(args.maps, allow_pickle=False)
    if not isinstance(archive, np.lib.npyio.NpzFile):
        parser.error("Expected a three-scale NPZ from save_pooling. Re-run the model to generate it.")
    with archive:
        required = {"format", "subject_id", "view", "branch_order", *(f"map{d}" for d in SIZES)}
        if not required.issubset(archive.files) or str(archive["format"]) != FORMAT:
            parser.error("Unrecognized rollout. Generate a three-scale archive with save_pooling.")
        if str(archive["subject_id"]) != args.subject.name or str(archive["view"]) != args.view:
            parser.error("Rollout belongs to another subject or view")
        # Older v1 archives recorded experimental switches even when disabled.
        if any(bool(archive[k]) for k in ("symmetric", "skip_first") if k in archive):
            parser.error("Experimental archive. Re-run save_pooling with the standard model.")
        order = str(archive["branch_order"])
        if sorted(order) != list("CLR"):
            parser.error("Invalid anatomical branch order in rollout")
        maps = {d: archive[f"map{d}"] for d in SIZES}
    data = load_subject(args.subject, args.view)
    ids, pixels, image, chosen = select_pooling(
        data, maps, top_percent=args.top_percent, edge=args.edge, seed=args.seed)
    view = np.unique(data.view)
    occupied = np.unique(pixels[view][pixels[view] >= 0])
    report = dict(method=FORMAT, branch_order=order, map_order="LRC", top_percent=args.top_percent,
                  seed=args.seed, occupied_pixels=len(occupied), selected_pixels=len(chosen))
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
                        pixel_lrc=pixels, score_lrc=image, selected_pixels=chosen,
                        attention_score=image.ravel()[pixels[ids]])
    if mesh is not None:
        for name, subset in [("selected", ids), ("overlap", hits)]:
            write_lines(out / (name + ".vtk"), mesh, data, subset, pixels, image)
    summary = json.dumps(report, indent=2, allow_nan=False)
    (out / "summary.json").write_text(summary + "\n", encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
