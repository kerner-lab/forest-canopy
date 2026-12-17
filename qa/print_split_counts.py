#!/usr/bin/env python3
"""
Print the FINAL train/test pixel counts each GFM model was actually fit/scored on,
per year, read from the metrics.json files run_gedi_prediction_30m.py writes.

Layout expected (same as aggregate_seed_sweep.py):
    <root>/<source>/seed_<n>/metrics.json        (or <root>/<source>/metrics.json)

These are the post-filter, post-stratified-sampling numbers (len(y) handed to the
model), unlike qa/count_measurements.py which counts what is in the (X,y) caches.
If a split was stratified-sampled, the pre-sampling count from
stratified_sample_info.json is shown as n_before.

Usage:
    python qa/print_split_counts.py --root 2019=outputs_seed_sweep_2019 \
                                    --root 2020=outputs_seed_sweep_2020
    python qa/print_split_counts.py --root 2019=... --csv split_counts.csv
"""

import argparse
import csv
import json
from pathlib import Path

SPLITS = ("train", "val", "test")


def split_n(metrics, split):
    block = metrics.get(split)
    if isinstance(block, dict):
        # train() returns {'train': {...}} which the caller may nest once more
        if "n_samples" not in block and isinstance(block.get(split), dict):
            block = block[split]
        return block.get("n_samples")
    return None


def find_runs(root: Path):
    """Yield (source, seed_label, metrics_path)."""
    for src_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        seed_dirs = sorted(src_dir.glob("seed_*"))
        if seed_dirs:
            for sd in seed_dirs:
                for m in sorted(sd.glob("metrics*.json")):
                    yield src_dir.name, sd.name, m
        else:
            for m in sorted(src_dir.glob("metrics*.json")):
                yield src_dir.name, "-", m


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", action="append", required=True, metavar="YEAR=DIR",
                    help="year label and its sweep output root; repeat per year")
    ap.add_argument("--csv", default=None, help="also write all rows to this CSV")
    args = ap.parse_args()

    rows = []
    for spec in args.root:
        year, _, d = spec.partition("=")
        root = Path(d)
        if not root.is_dir():
            print(f"[warn] {root} is not a directory, skipping")
            continue
        for source, seed, mpath in find_runs(root):
            metrics = json.loads(mpath.read_text())
            strat = {}
            sp = mpath.parent / "stratified_sample_info.json"
            if sp.exists():
                strat = json.loads(sp.read_text())
            row = {"year": year, "source": source, "seed": seed, "file": mpath.name}
            for s in SPLITS:
                row[f"n_{s}"] = split_n(metrics, s)
                nb = strat.get(s, {}).get("n_before") if isinstance(strat.get(s), dict) else None
                row[f"n_{s}_before_strat"] = nb
            rows.append(row)

    if not rows:
        print("No metrics.json found.")
        return

    fmt = lambda v: f"{v:,}" if isinstance(v, int) else "-"
    print(f"\n{'year':<6}{'source':<14}{'seed':<10}{'n_train':>14}{'n_val':>12}"
          f"{'n_test':>12}   train before strat")
    print("-" * 86)
    for r in sorted(rows, key=lambda r: (r["year"], r["source"], r["seed"])):
        print(f"{r['year']:<6}{r['source']:<14}{r['seed']:<10}{fmt(r['n_train']):>14}"
              f"{fmt(r['n_val']):>12}{fmt(r['n_test']):>12}   {fmt(r['n_train_before_strat'])}")

    # Per year/source summary: flag seeds that disagree, and sources that disagree on test n.
    print("\nSummary (unique counts across seeds):")
    by_year = {}
    for r in rows:
        by_year.setdefault(r["year"], {}).setdefault(r["source"], []).append(r)
    for year, srcs in sorted(by_year.items()):
        test_ns = {}
        for source, rs in sorted(srcs.items()):
            tr = sorted({r["n_train"] for r in rs if r["n_train"] is not None})
            te = sorted({r["n_test"] for r in rs if r["n_test"] is not None})
            test_ns[source] = te
            flag = "  <-- seeds disagree" if len(tr) > 1 or len(te) > 1 else ""
            print(f"  {year} {source:<14} train={[f'{n:,}' for n in tr]}  "
                  f"test={[f'{n:,}' for n in te]}  ({len(rs)} run(s)){flag}")
        distinct = {tuple(v) for v in test_ns.values()}
        if len(distinct) > 1:
            print(f"  [!] {year}: test n differs across sources -> models are NOT scored "
                  f"on the same pixel set")
        else:
            print(f"  [ok] {year}: every source has the same test n")

    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"\nWrote {args.csv}")


if __name__ == "__main__":
    main()
