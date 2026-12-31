"""Run from TractoFormer-MVIT-main with python -m g1g2."""
import argparse
import csv
from pathlib import Path

from .protocol import Pairs, prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    prep = sub.add_parser("prepare", help="Create paired FA1 views from aligned streamline data")
    prep.add_argument("--fa-dir", required=True, type=Path)
    prep.add_argument("--folds", required=True, type=Path)
    train = sub.add_parser("train", help="Train one held-out fold")
    train.add_argument("--fold", type=int, choices=range(5), required=True)
    test = sub.add_parser("evaluate", help="Replay held-out G2 and score the five folds")
    test.add_argument("--output", type=Path, required=True)
    test.add_argument("--vtk", action="store_true")
    for p in (prep, train, test):
        p.add_argument("--cache", type=Path, required=True)
    for p in (prep, test):
        p.add_argument("--subjects", type=Path, required=True)
    for p in (train, test):
        p.add_argument("--weights", type=Path, required=True)
        p.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    args = parser.parse_args()
    if args.action == "prepare":
        with args.folds.open(newline="") as f:
            rows = list(csv.DictReader(f))
        folds = {r["SUB_ID"]: int(r["fold"]) for r in rows}
        if len(rows) != len(folds):
            parser.error("Pass exactly one fold row per participant")
        prepare(args.cache, args.subjects, args.fa_dir, folds)
    elif args.action == "train":
        from .train import fit
        fit(Pairs(args.cache), args.weights, args.fold, args.device)
    else:
        from .evaluate import evaluate
        evaluate(Pairs(args.cache), args.weights, args.subjects, args.output, args.device, args.vtk)


if __name__ == "__main__":
    main()
