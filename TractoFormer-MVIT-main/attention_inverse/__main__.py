"""Back-project a native attention map to streamline IDs and Slicer bundles."""
import argparse
import json
from pathlib import Path

import numpy as np

from .mapping import load_subject, select
from .vtk_io import read_lines, write_lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("subject", type=Path, help="Subject directory produced by embed.py")
    parser.add_argument("maps", type=Path, help="Native [3,D,D] NPY or NPZ, before display transforms")
    parser.add_argument("output", type=Path, help="New directory")
    parser.add_argument("--key", default="cls5", help="NPZ member name")
    parser.add_argument("--view", default="da-full")
    parser.add_argument("--order", default="LRC", help="Input map channels, e.g. CLR")
    parser.add_argument("--edge", choices=["exclude", "numpy"], default="exclude")
    parser.add_argument("--threshold", type=float, default=2.0)
    parser.add_argument("--tract", default="CST", help="Reference tract name without T_ or side")
    parser.add_argument("--no-vtk", action="store_true", help="Compute IDs and counts only")
    args = parser.parse_args()
    data = load_subject(args.subject, args.view)
    raw = np.load(args.maps, allow_pickle=False)
    if isinstance(raw, np.lib.npyio.NpzFile):
        with raw as archive:
            raw = archive[args.key]
    ids, pixels, z = select(data, raw, threshold=args.threshold, order=args.order, edge=args.edge)
    view = np.unique(data.view)
    targets = view[data.tracts[view] == args.tract]
    hits = ids[data.tracts[ids] == args.tract]
    counts = {str(t): int((data.tracts[ids] == t).sum()) for t in np.unique(data.tracts)}
    report = dict(view=args.view, grid=z.shape[-1], map_order=args.order, edge=args.edge,
                  threshold=args.threshold, unique_view_lines=len(view),
                  excluded=int((pixels[view] < 0).sum()), selected=len(ids),
                  reference_tract=args.tract, reference_count=len(targets), overlap=len(hits),
                  recall=len(hits)/len(targets) if len(targets) else None,
                  precision=len(hits)/len(ids) if len(ids) else None,
                  tract_counts=dict(sorted(counts.items(), key=lambda pair: -pair[1])))
    out = args.output
    if out.exists():
        parser.error("Choose a new output directory")
    mesh = None if args.no_vtk or not len(ids) else read_lines(data)
    out.mkdir(parents=True)
    np.savez_compressed(out / "selection.npz", ids=ids, reference_ids=targets, overlap_ids=hits,
                        pixel_lrc=pixels, z_lrc=z, attention_z=z.ravel()[pixels[ids]])
    if mesh is not None:
        for name, subset in [("selected", ids), ("overlap", hits)]:
            write_lines(out / (name + ".vtk"), mesh, data, subset, pixels, z)
    summary = json.dumps(report, indent=2, allow_nan=False)
    (out / "summary.json").write_text(summary + "\n", encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
