# evee-clinvar

Code for the pub [*Auditing EVEE’s explanations of pathogenicity predictions for missense variants*](https://thestacks.org/publications/follow-up-evee-clinvar): a minimal, self-contained reproduction of its
results and figures.

Assessing the relationship between EVEE’s disruption profiles and pathogenicity predictions, we find that, while
profiles capture relevant information, top features from several attribution-based approaches are better than top
disruption features for reproducing EVEE predictions.

## Abstract

The Evo Variant Effect Explorer (EVEE) uses Evo 2 7B embeddings to predict the pathogenicity of genetic variants
within the ClinVar database. The EVEE model matches state-of-the-art performance on variant effect prediction while
also providing a “disruption profile” of interpretable biological features associated with each variant and its
reference. In other words, not only can EVEE accurately predict which variants are pathogenic, but it can offer
potential biological mechanisms for why the variant may be pathogenic.

Beyond EVEE’s application to the ClinVar dataset, the framework is a methodological advance for interpreting opaque
transformer models used for complex decision tasks, where some measure of explanation of the model’s decision is also
shared. We aim to evaluate the application of this method to the ClinVar dataset and propose modifications that could
improve interpretability.

We tested how much of EVEE's pathogenicity prediction can be recovered from the disruption features it displays. We
trained student models to reproduce EVEE's pathogenicity probabilities for all ClinVar variants, using only each
variant's top disruption features as input. We evaluated them on 2.5 million missense variants, along with several
alternatives in which the top features were chosen to reproduce predictions. This approach allows us to directly audit
the top disruption features of each variant from EVEE using only the released probability predictions and annotation
outputs. We only measure whether top features carry the information behind EVEE's score, not whether they name the
correct biological mechanism.

We found that student models trained only on the top disruption-profile features for each variant were worse at
reproducing EVEE predictions than some other approaches in which top features were derived from attribution to a
surrogate prediction. They were also slightly but significantly worse than a student model trained on top features
selected by a missense consequence classifier that had never seen any pathogenicity labels. However, increasing the
length of the top feature list allowed the disruption-feature model to catch up to the missense-feature model, and
decrease the gap to the attribution-feature models.

Interpretations of why a variant could be pathogenic or not could be valuable for considering variants of uncertain
significance. While the annotation models that produce the disruption profiles are a useful method for characterizing
Evo 2 embeddings, they do not directly explain the pathogenicity prediction. We show that top features for each
variant derived directly from the prediction of a surrogate model reproduce EVEE’s covariance probe pathogenicity
predictions better than top disruption features. These attributions are exact for the surrogate models we trained, not
for EVEE's covariance probe, so they identify features that can reconstruct EVEE's score rather than features EVEE
necessarily uses. Different surrogates also chose largely different features that performed about equally well, so no
single feature list should be read as optimal.

We wrote this for researchers in interpretability and foundation models for biology.

## Implementation

- **Glass box**: a bias-free residual MLP (768 wide, 1 input projection + 4 normalized residual
  blocks, PReLU, detached layer norm, dropout 0.2), formerly "V209". Its logit equals
  `sum(grad * x)` exactly.
- **Centred inputs**: `x = (raw - base) / scale`. `base` is a delta of 0 with each reference value at its
  training-fold missense mean (the ROAR masking baseline). `scale` is the training-row standard deviation.
  A masked head is therefore exactly zero, and exact attributions are measured from the baseline variant.
- **Intercept** (`model.intercept`): the trunk is bias-free; `head` (default) adds a bias to the output
  layer only, so `logit = sum(grad * x) + b` exactly and the baseline variant (every head masked)
  predicts exactly `b`. `input` instead appends a constant 1 that is never masked (a first-layer bias,
  `configs/first_layer_bias.yaml`); `none` is fully bias-free. Some intercept is required: without one a
  sparse student's centred input is almost all zeros and its logit is pinned near 0 (fold 1 display
  student: R² 0.424 with none, 0.593 with `input`, 0.596 with `head`).
- **Inputs**: 184 head-view units (92 regional + 92 site heads). Each unit owns two columns, its delta
  (`u`) and its reference value (`u + 184`), so the model sees 368 inputs (369 with the intercept input).
- **Target**: EVEE's released pathogenicity probability. The loss is soft BCE, with early stopping on
  validation-missense MSE and a post-hoc temperature folded into the head.
- **Arms**:
  - `full`: all units.
  - `evee`: EVEE's display rule, which keeps the top 10 regional heads with |delta| ≥ 0.2 plus the top 10
    site heads with |delta| ≥ 0.1 (about 6.5 heads per missense variant). A student is retrained from
    scratch with every other unit set to the baseline.

## Data
Paths are set in `configs/default.yaml` relative to `data_root`. The data root can be overridden with
`--data-root` or `$GLASSBOX_ROAR_DATA`.

| key | file | contents |
|---|---|---|
| `cohort` | `cohort.parquet` | `gene_group` (fold and bootstrap unit), `gene_name` (display only, for misses and misleading), `consequence_class`, `label_binary`, `outer_fold` (5 gene-disjoint folds), `inner_bucket` (0–99 per-gene hash; < 15 = validation) |
| `features` | `regional_site_ref_deltas.npy` | float32 (4,247,870 × 368) |
| `target` | `evee_probability.npy` | EVEE probability per row |

## Usage
```
uv sync --extra test   # installs the exact versions pinned in uv.lock into .venv
uv run glassbox-roar train    --config configs/default.yaml --fold 1 --arm full --out runs/centered
uv run glassbox-roar train    --config configs/default.yaml --fold 1 --arm evee --out runs/centered
uv run glassbox-roar evaluate --config configs/default.yaml --fold 1 --out runs/centered
uv run pytest
```

Tested on Ubuntu 24.04 (glibc 2.39), Python 3.12 (`.python-version`), torch 2.14.1 with CUDA 13.0, on one NVIDIA
A10G (24 GB). The published runs were trained on this setup.
Training resumes from `state.pt`. Outputs go to `runs/<name>/fold_XX/`:
- `normalizer.npz`;
- `<arm>/{raw,calibrated}.pt` and `<arm>/complete.json`;
- `metrics.json`, with R² / MSE against EVEE on held-out missense and ClinVar AUROC on labeled held-out
  missense, each with gene-bootstrap 95% CIs.

## Reference (fold 1, `configs/default.yaml`)
`metrics.json` from the commands above should match the published run:

| arm | R² | AUROC |
|---|---|---|
| full | 0.734 | 0.948 |
| evee | 0.596 | 0.917 |
| EVEE score | — | 0.970 |

GPU training is not bit-for-bit deterministic (`torch.use_deterministic_algorithms` is not set). Retraining
fold 1 with a second seed moved R² by up to 0.002 and AUROC by less than 0.001, so expect agreement to within
about ±0.005 R² and ±0.002 AUROC.

## Distance extension
`configs/distance.yaml` adds, for each selected regional head, its binned peak distance from the variant: a
one-hot |distance| bin (0, 1–10, 11–100, 101–1,000, 1,000–10,000, >10,000 bp) and the sign, 7 inputs per head,
zero for unselected heads so the baseline is unchanged. The matrix is `data_distance.tar.zst` on Zenodo, or
`scripts/prepare_from_evee.py --distance` from the EVEE release. Students reuse the main run's masks and
normalizer:
```
for fold in 1 2 3 4 5; do for arm in full treeshap_matched glassbox_matched clinvar_matched missense_matched evee; do
  uv run glassbox-roar train --config configs/distance.yaml --out runs/distance --masks-from runs/main --fold $fold --arm $arm
done; uv run glassbox-roar evaluate --config configs/distance.yaml --out runs/distance --masks-from runs/main --fold $fold; done
```
Pooled over the five folds (2,463,049 held-out missense variants), distance raised R² from 0.590 to 0.605 for the
display student and from 0.596 to 0.610 for the missense-selected student (AUROC +0.002 for both); missense stayed
ahead of the display in every fold. Across all six students (`full`, `treeshap_matched`, `glassbox_matched`,
`clinvar_matched`, `missense_matched`, `evee`; train each with `--arm`), distance raised pooled R² by 0.008 (full)
to 0.015 (display) and AUROC by up to 0.002 (unchanged for `full`), and the ranking of the six was the same with
and without distance in every fold. Reference outputs are in Zenodo's `reference_summary/distance/`.

## Reproducing the pub's figures

`scripts/reproduce.sh` rebuilds every summary table and figure. It has three stages:

```
scripts/reproduce.sh download   # fetches data + pretrained runs from Zenodo (record 24961001)
scripts/reproduce.sh figures    # (default) summaries and figures from the pretrained runs; one fold of GPU work (~15 min)
scripts/reproduce.sh train      # retrain everything first (5 folds, ~100 GPU-hours), then figures
```

The [Zenodo bundle](https://doi.org/10.5281/zenodo.24961001) holds `data.tar.zst`, `data_evee_features.tar.zst`, `runs.tar.zst` and `reference_summary.tar.zst`,
with SHA-256 checksums in `MANIFEST.sha256`; `download` also checks each file against Zenodo's md5. The
`reference_summary` archive unpacks to `$RUNS/reference_summary/` and holds the authors' `summary/*.json` and
`*.md`. The figure stage recomputes `$RUNS/main/summary/` from the pretrained runs, so compare the two
directories: numbers that come straight from the shipped predictions should match exactly, and the one-fold GPU
steps should match within the tolerance given above.

Environment: `PY` (python with the package installed; default `.venv/bin/python`), `DATA` (data root, see the
table above; default the sibling-repo layout in `configs/default.yaml`), `RUNS` (directory holding `main/`
and `vocabulary/`; default `runs`), `FORCE=1` to recompute summaries that already exist.

The figure stage expects, under `$RUNS`:

| path | contents |
|---|---|
| `main/config.resolved.yaml` | the resolved config of the main run |
| `main/fold_0X/normalizer.npz` | centring baseline and scale for the fold |
| `main/fold_0X/<arm>/calibrated.pt` | every glass box student (`full`, `evee`, `<selector>_<budget>`, `maskonly_*`), temperature folded in |
| `main/fold_0X/selectors/{clinvar,missense}/calibrated.pt`, `selectors/lightgbm/model.txt` | the ranking models |
| `main/fold_0X/masks/<arm>.npy` | packed per-variant unit masks (regenerable with `glassbox-roar masks`) |
| `main/fold_0X/predictions/<arm>[__replicate_2\|__valueswap].npy` | held-out missense predictions (regenerable with `evaluate` / `valueswap`) |
| `main/fold_0X/lgbm_students/<arm>[__valueswap].npy` | LightGBM student predictions |
| `vocabulary/<set>/{config.resolved.yaml, fold_0X/{normalizer.npz, full/calibrated.pt, predictions/full.npy}}` | full students on the larger vocabularies (`configs/vocabulary/*.yaml`) |

Data files beyond the three in the table above: `feature_names.json` (head names) and `heads.json` (head →
protein family), keyed `feature_names` and `head_info` in `configs/default.yaml`; the vocabulary runs need
`x650.npy` and `eff.npy` from `configs/vocabulary/*.yaml`.

> **Warning:** `x650.npy` (11 GB) and `eff.npy` (0.4 GB) are not in the Zenodo bundle. The figure stage does not
> need them, because the bundle ships the trained vocabulary models and their predictions, but retraining the
> vocabulary runs (`reproduce.sh train`) does, and stops early if they are missing. Build both from the EVEE release
> (doi:10.5281/zenodo.19701997, about 35 GB of shards):
> `scripts/prepare_from_evee.py --shards <dir> --data $DATA --x650 --eff`. `eff.npy` holds 22 EVEE heads that
> approximate substitution and constraint scores (BLOSUM62, Grantham, CADD, REVEL, AlphaMissense and others); they
> are EVEE probe outputs, not the original tools' scores.

Outputs: `$RUNS/main/summary/*.json` (the ROAR table, LightGBM students, conservative tests, gap recovered,
attribution agreement, missed and misleading features, reference vs delta, occlusion) and figures in
`$RUNS/main/figures_pub/`: the keep-and-retrain figures (display count, fixed budget, with and without random,
paired differences; LightGBM-student versions in `figures_pub/figures_pub_lgbm/`), the vocabulary figure, the
missed-mechanism figures per cohort, explanation consensus and occlusion agreement, each as PDF, SVG and PNG.
The pub's figures are also copied under their pub names:

| pub name | source |
|---|---|
| `fig4_budget_display_diffs` | `figure_budget_display_diffs` |
| `fig5_budget_twenty_diff` | `figure_budget_twenty_diffs` |
| `fig6_vocabulary_refs` | `glassbox_roar.vocabulary plot_refs_all` (all-missense R²) |
| `fig7_misses_clinvar_evee_hi` | `figure_misses_clinvar_evee_hi_c0p3` |
| `fig8_misses_clinvar_evee_hi_heads` | `figure_misses_clinvar_evee_hi_c0p3_heads` |
| `fig9_explanation_consensus` | `explanation_consensus_gb_lgbm` (glass box vs LightGBM overlap beyond chance) |
| `fig10_occlusion` | `figure_occlusion` (`scripts/pilot_figures.py --occlusion-only --no-titles`) |

`ALL_FIGURES=1` additionally writes the supplementary figures (budget, leakage control, value swap, misleading
features, remaining vocabulary plots) to `$RUNS/main/figures/`.
