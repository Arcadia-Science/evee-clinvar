#!/usr/bin/env bash
# Reproduce every summary table and figure of the EVEE faithfulness pub from the Zenodo bundle.
#
#   scripts/reproduce.sh download   # fetch and unpack the Zenodo bundle (data + pretrained runs) into $DATA / $RUNS
#   scripts/reproduce.sh figures    # (default) all summaries and figures from the pretrained runs; no training
#   scripts/reproduce.sh train      # retrain everything (5 folds, ~100 GPU-hours), then figures
#
# Environment (all optional):
#   PY        python with the package installed       (default .venv/bin/python; `uv sync` installs the locked versions)
#   DATA      data root; sets GLASSBOX_ROAR_DATA       (default ../.. i.e. the sibling-repo layout, see configs/default.yaml)
#   RUNS      directory holding main/ and vocabulary/  (default runs)
#   ZENODO    Zenodo record id for `download`            (default 24961001, doi:10.5281/zenodo.24961001)
#   FROM_EVEE=1  rebuild the EVEE feature matrix from the EVEE release (~35 GB) instead of data_evee_features.tar.zst
#   FORCE=1   recompute summaries that already exist
#   GPU_JOBS  parallel GPU training jobs for `train`   (default 5)
#
# Layout the figure stage expects under $RUNS (what the Zenodo bundle unpacks to):
#   main/config.resolved.yaml
#   main/fold_0{1..5}/normalizer.npz, full/calibrated.pt, <arm>/calibrated.pt, selectors/{clinvar,missense}/calibrated.pt,
#       selectors/lightgbm/model.txt, masks/<arm>.npy, predictions/<arm>[__replicate_2|__valueswap].npy,
#       lgbm_students/<arm>[__valueswap].npy
#   vocabulary/<set>/{config.resolved.yaml, fold_0X/{normalizer.npz, full/calibrated.pt, predictions/full.npy}}
set -euo pipefail
cd "$(dirname "$0")/.."
STAGE=${1:-figures}
PY=${PY:-.venv/bin/python}
RUNS=${RUNS:-runs}
RUN=$RUNS/main
CFG=configs/default.yaml
export GLASSBOX_ROAR_DATA=${DATA:-$(cd "$(dirname "$CFG")/../.." && pwd)}
export PYTHONPATH=src
FOLDS="1 2 3 4 5"
SETS="delta325 ref650 sub656 conunsup661 con672"
log() { printf '%s %s\n' "$(date +%H:%M:%S)" "$*"; }
fresh() { [ -n "${FORCE:-}" ] || [ ! -e "$1" ]; }   # true when the target should be (re)built

if [ "$STAGE" = download ]; then
  ZENODO=${ZENODO:-24961001}                 # this pub's data + pretrained runs, doi:10.5281/zenodo.24961001
  EVEE_ZENODO=19701997                       # EVEE release, doi:10.5281/zenodo.19701997 (the five clean_shard_*.parquet)
  DL=${DOWNLOADS:-downloads}; EVEE_SHARDS=${EVEE_SHARDS:-$DL/evee}
  mkdir -p "$RUNS" "$GLASSBOX_ROAR_DATA" "$DL" "$EVEE_SHARDS"
  fetch() {  # fetch <record id> <dest dir>: every file of a record, md5-checked, skipping files already present and intact
    curl -sSL "https://zenodo.org/api/records/$1" |
      "$PY" -c 'import json,sys; [print(f["key"], f["checksum"].split(":")[1], f["links"]["self"]) for f in json.load(sys.stdin)["files"]]' |
      while read -r name md5 url; do
        case "$name" in data_evee_features*) [ -n "${FROM_EVEE:-}" ] && { log "skip $name (FROM_EVEE)"; continue; } ;; esac
        if [ -e "$2/$name" ] && [ "$(md5sum < "$2/$name" | cut -d" " -f1)" = "$md5" ]; then log "have $name"; continue; fi
        log "fetching $name"; curl -L --retry 5 -o "$2/$name" "$url"
        [ "$(md5sum < "$2/$name" | cut -d" " -f1)" = "$md5" ] || { log "md5 mismatch: $name"; exit 1; }
      done
  }
  log "record $ZENODO -> $DL"; fetch "$ZENODO" "$DL"
  for f in "$DL"/runs*.tar*; do log "unpack $f"; tar -xf "$f" -C "$RUNS"; done
  # the authors' summaries, for comparison; kept out of main/summary so the figure stage still recomputes them
  for f in "$DL"/reference_summary*.tar*; do log "unpack $f"; tar -xf "$f" -C "$RUNS"; done
  for f in "$DL"/data*.tar*; do
    case "$f" in */data_evee_features*) [ -n "${FROM_EVEE:-}" ] && continue ;; esac
    log "unpack $f"; tar -xf "$f" -C "$GLASSBOX_ROAR_DATA"
  done
  if [ -e "$GLASSBOX_ROAR_DATA/evee-features-184-ref/outputs/prepared/regional_site_ref_deltas.npy" ] && [ -z "${FROM_EVEE:-}" ]; then
    log "download done (EVEE feature matrix from data_evee_features.tar.zst; FROM_EVEE=1 rebuilds it from the EVEE release)"; exit 0
  fi
  log "EVEE record $EVEE_ZENODO -> $EVEE_SHARDS (~35 GB; set EVEE_SHARDS to reuse a copy)"; fetch "$EVEE_ZENODO" "$EVEE_SHARDS"
  log "building EVEE feature arrays"
  "$PY" scripts/prepare_from_evee.py --shards "$EVEE_SHARDS" --data "$GLASSBOX_ROAR_DATA"
  log "download done; $EVEE_SHARDS can be deleted"; exit 0
fi

if [ "$STAGE" = train ]; then
  # The vocabulary runs read two matrices that are NOT in the Zenodo bundle. Check now, before ~100 GPU-hours.
  for f in evee-features-650/outputs/prepared/x650.npy evee-features-650/outputs/prepared/eff.npy; do
    if [ ! -e "$GLASSBOX_ROAR_DATA/$f" ]; then
      log "WARNING: $GLASSBOX_ROAR_DATA/$f is missing; the vocabulary runs need it and the Zenodo bundle does not ship it."
      log "Build it from the EVEE release (doi:10.5281/zenodo.19701997, ~35 GB of shards), then rerun:"
      log "  $PY scripts/prepare_from_evee.py --shards <dir with clean_shard_*.parquet> --data $GLASSBOX_ROAR_DATA --x650 --eff"
      exit 1
    fi
  done
  log "glass box pipeline: folds $FOLDS"
  "$PY" -m glassbox_roar.cli pipeline --config $CFG --out "$RUN" --folds $FOLDS --gpu-jobs "${GPU_JOBS:-5}"
  # every student the summaries and LightGBM figures read: `full`, the value arms and the `maskonly_*` leakage controls
  LGBM_ARMS=$("$PY" -c 'from glassbox_roar.lgbm_students import ARMS, MASK_ONLY_ARMS
print(" ".join(["full"] + [a for v in ARMS.values() for a in v] + MASK_ONLY_ARMS))')
  for f in $FOLDS; do
    log "LightGBM students fold $f"
    "$PY" -m glassbox_roar.lgbm_students train --config $CFG --out "$RUN" --fold $f --save-models --arms $LGBM_ARMS
    "$PY" -m glassbox_roar.lgbm_students valueswap --config $CFG --out "$RUN" --fold $f
  done
  for s in $SETS; do for f in $FOLDS; do
    log "vocabulary $s fold $f"
    for step in prepare train evaluate; do
      "$PY" -m glassbox_roar.cli $step --config configs/vocabulary/$s.yaml --out "$RUNS/vocabulary/$s" --fold $f \
        $( [ $step = train ] && echo --arm full )
    done
  done; done
  FORCE=1
fi

# ---- summaries ---------------------------------------------------------------------------------------
S=$RUN/summary; mkdir -p "$S"
fresh "$S/summary.json" && { log summarize; "$PY" -m glassbox_roar.cli summarize --config $CFG --out "$RUN" --folds $FOLDS; }
fresh "$S/lgbm_students.json" && { log "lgbm summarize"; "$PY" -m glassbox_roar.lgbm_students summarize --config $CFG --out "$RUN"; }
fresh "$S/lgbm_figure_summary.json" && { log "lgbm figure summary"; "$PY" scripts/lgbm_figure_summary.py --run "$RUN" --out "$S/lgbm_figure_summary.json"; }
fresh "$S/conservative_tests.json" && { log "conservative tests"; "$PY" scripts/conservative_tests.py "$S/conservative_tests.json" --run "$RUN" --summary "$S/summary.json"; }
fresh "$S/conservative_tests_lgbm.json" && "$PY" scripts/conservative_tests.py "$S/conservative_tests_lgbm.json" --run "$RUN" --summary "$S/lgbm_figure_summary.json" --preds lgbm_students
fresh "$S/gap_recovered.json" && { log "gap recovered"; "$PY" scripts/gap_recovered.py --run "$RUN" --out "$S/gap_recovered.json"; }
fresh "$S/gap_recovered_lgbm.json" && "$PY" scripts/gap_recovered.py --run "$RUN" --out "$S/gap_recovered_lgbm.json" --preds lgbm_students
fresh "$S/attribution_agreement.json" && { log "attribution agreement (fold 1, GPU)"; "$PY" -m glassbox_roar.agreement data "$RUN" --fold 1; }
fresh "$S/miss_data_c0.3.json" && { log "missed mechanisms"; "$PY" -m glassbox_roar.misses data "$RUN" --cutoff 0.3; }
fresh "$S/misleading_c0.3.json" && { log "misleading features"; "$PY" -m glassbox_roar.misleading data "$RUN" --cutoff 0.3; }
fresh "$S/ref_vs_delta_misses.json" && { log "reference vs delta in misses"; "$PY" scripts/ref_vs_delta_misses.py --run "$RUN" --out "$S/ref_vs_delta_misses.json"; }
fresh "$S/occlusion_fold01.json" && { log "occlusion (fold 1, GPU)"; "$PY" -m glassbox_roar.occlusion "$RUN" --fold 1; }
fresh "$RUNS/vocabulary/summary.json" && { log "vocabulary summarize"; "$PY" -m glassbox_roar.vocabulary summarize "$RUNS"; }
fresh "$RUNS/vocabulary/summary_low_budget.json" && { log "vocabulary summarize_low"; "$PY" -m glassbox_roar.vocabulary summarize_low "$RUNS" --out "$RUNS/vocabulary"; }

# ---- figures -----------------------------------------------------------------------------------------
# Everything lands in $RUNS/main/figures_pub (LightGBM-student versions in figures_pub/figures_pub_lgbm):
# the keep-and-retrain figures (display count, fixed budget, with/without random, paired differences), the
# vocabulary figure (all-missense R², as in the keep-and-retrain figures), the missed-mechanism figures,
# explanation consensus and occlusion agreement. The pub's figures are copied under their pub names:
#   fig4_budget_display_diffs   fig5_budget_twenty_diff            fig6_vocabulary_refs
#   fig7_misses_clinvar_evee_hi fig8_misses_clinvar_evee_hi_heads
#   fig9_explanation_consensus  (explanation_consensus_gb_lgbm)    fig10_occlusion (figure_occlusion)
# Each figure is written as pdf, svg and png.
P=$RUN/figures_pub; mkdir -p "$P/figures_pub_lgbm"
log "keep-and-retrain figures -> $P"
"$PY" scripts/oct28_figs.py --summary "$S/summary.json" --out "$P" --tests "$S/conservative_tests.json"
"$PY" scripts/oct28_figs.py --summary "$S/lgbm_figure_summary.json" --out "$P/figures_pub_lgbm" --student LightGBM --tests "$S/conservative_tests_lgbm.json"
log "vocabulary figure";        "$PY" -m glassbox_roar.vocabulary plot_refs_all "$RUNS" --out "$P/fig6_vocabulary_refs"
log "missed mechanism figures"; "$PY" -m glassbox_roar.misses plot "$RUN" --cutoff 0.3 --out "$P"   # figure_misses_<cohort>_c0p3{,_heads}.*
log "explanation consensus";    "$PY" -m glassbox_roar.agreement plot "$RUN" --out "$P"           # explanation_consensus{,_gb_lgbm}.*
log "occlusion figures";        "$PY" scripts/occlusion_figure.py "$S/occlusion_fold01.json" "$P"  # occlusion_consensus.*
"$PY" scripts/pilot_figures.py --run "$RUN" --out "$P" --occlusion-only --no-titles                 # figure_occlusion.*
for pair in figure_budget_display_diffs:fig4_budget_display_diffs figure_budget_twenty_diffs:fig5_budget_twenty_diff \
            figure_misses_clinvar_evee_hi_c0p3:fig7_misses_clinvar_evee_hi figure_misses_clinvar_evee_hi_c0p3_heads:fig8_misses_clinvar_evee_hi_heads \
            explanation_consensus_gb_lgbm:fig9_explanation_consensus figure_occlusion:fig10_occlusion; do
  for ext in pdf svg png; do cp "$P/${pair%%:*}.$ext" "$P/${pair##*:}.$ext"; done
done

# Supplementary figures (budget/leakage/value-swap originals, misleading features, remaining vocabulary plots)
# are opt-in and go to $RUNS/main/figures: ALL_FIGURES=1 scripts/reproduce.sh
if [ -n "${ALL_FIGURES:-}" ]; then
  F=$RUN/figures; mkdir -p "$F"
  log "supplementary figures -> $F"
  "$PY" -m glassbox_roar.figures "$S/summary.json" --out "$F"
  "$PY" -m glassbox_roar.misleading plot "$RUN" --cutoff 0.3 --out "$F/misses"
  for step in plot plot_scaled plot_scaled_low plot_scaled_selectors plot_scaled_selectors_paired; do
    "$PY" -m glassbox_roar.vocabulary $step "$RUNS"
  done
fi
log "done: summaries in $S, figures in $P (LightGBM students in $P/figures_pub_lgbm)"
