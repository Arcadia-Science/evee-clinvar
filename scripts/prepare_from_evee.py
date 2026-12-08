"""Rebuild the two EVEE feature arrays from the public EVEE Zenodo shards (doi:10.5281/zenodo.19701997).

    python scripts/prepare_from_evee.py --shards <dir with clean_shard_{0..4}.parquet> --data $DATA
    python scripts/prepare_from_evee.py ... --check <dir>   # compare with reference copies of the arrays

Rows follow $DATA/consequence/outputs/regional_delta_oof/prepared/cohort.parquet (shipped in our Zenodo record).
Column specs are configs/evee_columns/*.json:
    delta_X = var_X - ref_X, site_X = 0_var_X - 0_ref_X, ref_X = ref_X, site_ref_X = 0_ref_X, eff_X = eff_X  (float32)
Writes
    $DATA/evee-features-184-ref/outputs/prepared/regional_site_ref_deltas.npy   always
    $DATA/evee-features-650/outputs/prepared/x650.npy                           with --x650 (11 GB)
    $DATA/evee-features-650/outputs/prepared/eff.npy                            with --eff (0.4 GB)
x650 and eff are not in the Zenodo bundle and the figure stage does not read them; they are needed only to
retrain the vocabulary runs (configs/vocabulary/*.yaml; eff for con672, conunsup661 and sub656). eff holds 22
EVEE heads that approximate substitution and constraint scores (BLOSUM62, Grantham, CADD, REVEL, AlphaMissense,
...); they are EVEE probe outputs, not the original tools' scores (those are the gt_* columns, never read here).
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
OUTPUTS = {"x650": "evee-features-650/outputs/prepared/x650.npy",
           "eff": "evee-features-650/outputs/prepared/eff.npy",
           "regional_site_ref_deltas": "evee-features-184-ref/outputs/prepared/regional_site_ref_deltas.npy"}
COHORT = "consequence/outputs/regional_delta_oof/prepared/cohort.parquet"


def recipe(name: str) -> tuple[str, str | None]:
    """(minuend, subtrahend) source columns for one output column."""
    for prefix, var, ref in (("site_ref_", None, "0_ref_"), ("site_", "0_var_", "0_ref_"),
                             ("delta_", "var_", "ref_"), ("ref_", None, "ref_"), ("eff_", None, "eff_")):
        if name.startswith(prefix):
            base = name.removeprefix(prefix)
            return (ref + base, None) if var is None else (var + base, ref + base)
    raise ValueError(f"unknown column {name}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--x650", action="store_true",
                    help="also build x650.npy (11 GB; only needed to retrain the vocabulary runs)")
    ap.add_argument("--eff", action="store_true",
                    help="also build eff.npy (0.4 GB; only needed to retrain the con672/conunsup661/sub656 vocabulary runs)")
    ap.add_argument("--check", type=Path, help="data root holding reference copies to compare against")
    args = ap.parse_args()
    ids = pd.Index(pq.read_table(args.data / COHORT, columns=["variant_id"])["variant_id"].to_pandas())
    if not ids.is_unique:
        raise ValueError("duplicate variant_id in cohort")
    n = len(ids)
    outputs = {k: v for k, v in OUTPUTS.items() if k not in ("x650", "eff") or getattr(args, k)}
    specs = {k: [recipe(c) for c in json.loads((ROOT / f"configs/evee_columns/{k}.json").read_text())] for k in outputs}
    needed = sorted({c for s in specs.values() for pair in s for c in pair if c})
    arrays, temps = {}, {}
    for k, rel in outputs.items():
        path = args.data / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        temps[k] = path.with_suffix(".tmp.npy")
        arrays[k] = np.lib.format.open_memmap(temps[k], mode="w+", dtype=np.float32, shape=(n, len(specs[k])))
    seen = np.zeros(n, bool)
    shards = sorted(args.shards.glob("clean_shard_*.parquet"))
    if len(shards) != 5:
        raise SystemExit(f"expected 5 clean_shard_*.parquet in {args.shards}, found {len(shards)}")
    for shard in shards:
        t = pq.read_table(shard, columns=["variant_id"] + needed)
        row = ids.get_indexer(t["variant_id"].to_pandas())
        keep = row >= 0
        row = row[keep]
        if seen[row].any():
            raise ValueError("duplicate cohort rows across shards")
        seen[row] = True
        cols = {c: t[c].to_numpy()[keep].astype(np.float32) for c in needed}
        del t
        for k, spec in specs.items():
            block = np.empty((len(row), len(spec)), np.float32)
            for j, (a, b) in enumerate(spec):
                block[:, j] = cols[a] if b is None else cols[a] - cols[b]
            arrays[k][row] = block
        print(f"{shard.name}: {len(row):,} rows", flush=True)
    if not seen.all():
        raise ValueError(f"shards cover {seen.sum():,}/{n:,} cohort rows")
    for k, rel in outputs.items():
        arrays[k].flush()
        del arrays[k]
        os.replace(temps[k], args.data / rel)
        print("wrote", args.data / rel)
    if args.check:
        for k, rel in outputs.items():
            new = np.load(args.data / rel, mmap_mode="r")
            old = np.load(args.check / rel, mmap_mode="r")
            worst, unequal = 0.0, 0
            for s in range(0, n, 200_000):
                a, b = np.asarray(new[s:s + 200_000]), np.asarray(old[s:s + 200_000])
                unequal += int((a.view(np.uint32) != b.view(np.uint32)).sum())
                worst = max(worst, float(np.nanmax(np.abs(a - b))) if a.size else 0.0)
            print(f"check {k}: {unequal:,} values differ bitwise, max abs diff {worst:.3g}")


if __name__ == "__main__":
    main()
