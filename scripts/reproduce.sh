#!/usr/bin/env bash
# Reproduce every summary table and figure of the EVEE faithfulness pub from the Zenodo bundle.
#
#   scripts/reproduce.sh download   # fetch and unpack the Zenodo bundle (data + pretrained runs) into $DATA / $RUNS
#   scripts/reproduce.sh figures    # (default) all summaries and figures from the pretrained runs; no training
#   scripts/reproduce.sh train      # retrain everything (5 folds, ~100 GPU-hours), then figures
#
# Environment (all optional):
#   PY        python with the package installed       (default .venv/bin/python; `uv venv && uv pip install -e .`)
#   DATA      data root; sets GLASSBOX_ROAR_DATA       (default ../.. i.e. the sibling-repo layout, see configs/default.yaml)
#   RUNS      directory holding main/ and vocabulary/  (default runs)
#   ZENODO    Zenodo record id for `download`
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
  : "${ZENODO:?set ZENODO=<record id>}"
  mkdir -p "$RUNS" "$GLASSBOX_ROAR_DATA"
  log "listing record $ZENODO"
  curl -sSL "https://zenodo.org/api/records/$ZENODO" |
    "$PY" -c 'import json,sys; [print(f["key"], f["links"]["self"]) for f in json.load(sys.stdin)["files"]]' |
    while read -r name url; do
      log "fetching $name"; curl -L --retry 5 -o "$name" "$url"
      case "$name" in
        runs*.tar*) tar -xf "$name" -C "$RUNS" ;;
        data*.tar*) tar -xf "$name" -C "$GLASSBOX_ROAR_DATA" ;;
      esac
    done
  log "download done"; exit 0
fi

if [ "$STAGE" = train ]; then
  log "glass box pipeline: folds $FOLDS"
  "$PY" -m glassbox_roar.cli pipeline --config $CFG --out "$RUN" --folds $FOLDS --gpu-jobs "${GPU_JOBS:-5}"
  for f in $FOLDS; do
    log "LightGBM students fold $f"
    "$PY" -m glassbox_roar.lgbm_students train --config $CFG --out "$RUN" --fold $f --save-models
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
F=$RUN/figures; mkdir -p "$F"
log "keep-and-retrain figures"
"$PY" -m glassbox_roar.figures "$S/summary.json" --out "$F"                       # budget, leakage control, value swap
"$PY" scripts/oct28_figs.py --summary "$S/summary.json" --out "$RUN/figures_oct28" --tests "$S/conservative_tests.json"
"$PY" scripts/oct28_figs.py --summary "$S/lgbm_figure_summary.json" --out "$RUN/figures_oct28_lgbm" --student LightGBM --tests "$S/conservative_tests_lgbm.json"
log "attribution agreement figure";  "$PY" -m glassbox_roar.agreement plot "$RUN"
log "missed mechanism figures";      "$PY" -m glassbox_roar.misses plot "$RUN" --cutoff 0.3
log "misleading feature figure";     "$PY" -m glassbox_roar.misleading plot "$RUN" --cutoff 0.3 --out "$F/misses"
log "occlusion figure";              "$PY" scripts/occlusion_figure.py "$S/occlusion_fold01.json" "$F"
log "vocabulary figures"
for step in plot plot_refs plot_scaled plot_scaled_low plot_scaled_selectors plot_scaled_selectors_paired; do
  "$PY" -m glassbox_roar.vocabulary $step "$RUNS"
done
# ---- pub figure labels ----------------------------------------------------------------------------------
# Copies of the figures used in the pub under their pub names (all formats: pdf, svg, png).
P=$RUN/figures_pub; mkdir -p "$P"
log "pub figures -> $P"
for pair in \
  "$RUN/figures_oct28/figure_budget_display_diffs:fig4_budget_display_diffs" \
  "$RUN/figures_oct28/figure_budget_twenty_diffs:fig5_budget_twenty_diff" \
  "$F/figure_vocabulary_refs:fig6_vocabulary_refs"; do
  src=${pair%%:*}; dst=${pair##*:}
  for ext in pdf svg png; do cp "$src.$ext" "$P/$dst.$ext"; done
done
log "done: summaries in $S, figures in $F and $RUN/figures_oct28{,_lgbm}, pub-labeled copies in $P"
