#!/usr/bin/env python3
"""Write glassbox_{matched,fixed,pooled} masks for every cohort row from the replicate-2 `full` selector."""
import argparse
from pathlib import Path
from glassbox_roar.attribution import glassbox_scorer, write_masks
from glassbox_roar.cli import load_model, device
from glassbox_roar.config import load_config
from glassbox_roar.data import load_dataset
from glassbox_roar.normalize import Normalizer

p = argparse.ArgumentParser()
p.add_argument("--src", type=Path, required=True); p.add_argument("--out", type=Path, required=True)
p.add_argument("--fold", type=int, required=True)
a = p.parse_args()
config = load_config(a.out / "config.resolved.yaml"); data = load_dataset(config)
src, dst = a.src / f"fold_{a.fold:02d}", a.out / f"fold_{a.fold:02d}"
scorer = glassbox_scorer(load_model(config, src / "replicate_2/full/calibrated.pt"),
                         Normalizer.load(dst / "normalizer.npz"), config, device())
print(write_masks({"glassbox": scorer}, data, config, dst))
