#!/usr/bin/env bash
# Selector-seed replication: build masks from the replicate-2 `full` glass-box selector, retrain the glass-box
# students on them with the primary student seed, and evaluate held-out missense rows.
#
#   scripts/selector_seed2.sh [SRC] [OUT]
#
#   SRC  run with fold_0X/replicate_2/full/calibrated.pt and fold_0X/normalizer.npz   (default runs/main)
#   OUT  output run                                                                (default runs/selector_seed2_masks)
#
# Then compare with the primary run:
#   PYTHONPATH=src .venv/bin/python scripts/conservative_tests.py runs/main/summary/seed2_tests.json --seed2 OUT
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
SRC=${1:-runs/main}
OUT=${2:-runs/selector_seed2_masks}
mkdir -p "$OUT/logs"
cp "$SRC/config.resolved.yaml" "$OUT/config.resolved.yaml"
for f in 1 2 3 4 5; do
  mkdir -p "$OUT/fold_0$f"
  cp "$SRC/fold_0$f/normalizer.npz" "$OUT/fold_0$f/normalizer.npz"
  $PY scripts/selector_seed2_masks.py --src "$SRC" --out "$OUT" --fold $f > "$OUT/logs/masks_fold0$f.log" 2>&1
done
for arm in glassbox_fixed glassbox_matched maskonly_glassbox_fixed maskonly_glassbox_matched; do
  for f in 1 2 3 4 5; do
    $PY -m glassbox_roar.cli train --config "$OUT/config.resolved.yaml" --out "$OUT" --fold $f --arm $arm \
      > "$OUT/logs/train_${arm}_fold0$f.log" 2>&1 &
  done
  wait
done
for f in 1 2 3 4 5; do
  $PY -m glassbox_roar.cli evaluate --config "$OUT/config.resolved.yaml" --out "$OUT" --fold $f \
    > "$OUT/logs/evaluate_fold0$f.log" 2>&1
done
