#!/usr/bin/env bash
# ============================================================================
# seed=42 PES (folds 1-3) + per-fold ablation sweep across:
#   1) HSL switches (--hsl_mode)
#   2) Branch  (causal vs semantic)
#   3) ConceptNet/LEDF/DTPS graph construction knobs
#
# Deprecated: pair/event feature-fusion sweeps (attention, gated_additive,
# cross_modal, attn_residual, bilinear, full) are intentionally disabled. New
# signal should enter through graph construction and hypergraph propagation.
#
# Phases are gated by env vars so you can resume / re-run a single phase:
#   RUN_PES=1            -> train PES checkpoints for folds in PES_FOLDS
#   RUN_HSL=1            -> run the 8 HSL ablations per fold
#   RUN_BRANCH=1         -> run the 4 branch ablations per fold
#   RUN_FUSION=1         -> deprecated no-op guard; do not use
#   FOLDS="1 2 3"        -> which folds to sweep stage-2 over (default: 1 2 3)
#   PES_FOLDS="2 3"      -> which folds need PES (default: skip fold-1 since
#                            its .pth is already on the server)
#
# Usage:
#   bash run_seed42_sweep.sh                      # everything
#   RUN_PES=0 RUN_HSL=0 bash run_seed42_sweep.sh  # only branch+fusion
#   FOLDS="1" bash run_seed42_sweep.sh            # only fold-1
# ============================================================================
set -euo pipefail

SEED=42
DATASET=ecl
NUM_EPOCH=20         # stage-2 epoch cap
PES_NUM_EPOCH=7      # stage-1 (PES) epoch cap; PES still has its own early stop
CONCEPTNET_PATH=${CONCEPTNET_PATH:-"data/conceptnet/conceptnet-assertions-5.7.0.csv.gz"}
FOLDS=${FOLDS:-"2 3"}
# Fold-1 PES is already trained on the server; only train fold-2/3 by default.
# The PES module itself was NOT modified in this round, so fold-1's existing
# .pth is still compatible.
PES_FOLDS=${PES_FOLDS:-"2 3"}

# PES for fold-2/3 is already on the server; skip by default.
RUN_PES=${RUN_PES:-0}
RUN_HSL=${RUN_HSL:-1}
RUN_BRANCH=${RUN_BRANCH:-1}
RUN_FUSION=${RUN_FUSION:-0}

# Stage-2 caches/checkpoints are keyed on build_mode_tag() and STAGE2_*_VERSION
# (bumped when graph-construction changes), so old runs do not collide with the
# new ones.

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
banner() {
    echo
    echo "============================================================"
    echo "$*"
    echo "============================================================"
}

# train_pes <fold>
train_pes() {
    local fold=$1
    banner "PES stage-1  | fold=${fold} seed=${SEED} (cap ${PES_NUM_EPOCH} epochs)"
    python train_pes_only.py \
        --dataset ${DATASET} --fold ${fold} --seed ${SEED} \
        --num_epoch ${PES_NUM_EPOCH}
}

# train_stage2 <fold> <hsl_mode> <branch_mode> <pair_fusion> <event_fusion>
train_stage2() {
    local fold=$1 hsl=$2 branch=$3 pf=$4 ef=$5
    banner "stage-2 fold=${fold} | hsl=${hsl} branch=${branch} pf=${pf} ef=${ef}"
    python train_stage2.py \
        --dataset ${DATASET} --fold ${fold} --seed ${SEED} --num_epoch ${NUM_EPOCH} \
        --hsl_mode ${hsl} --branch_mode ${branch} \
        --pair_fusion_method ${pf} --event_fusion_mode ${ef} \
        --conceptnet_path "${CONCEPTNET_PATH}" \
        --precompute_frozen_pes True
}

# ---------------------------------------------------------------------------
# Phase 0: PES stage-1 PTH files
# ---------------------------------------------------------------------------
if [[ ${RUN_PES} -eq 1 ]]; then
    for fold in ${PES_FOLDS}; do
        train_pes ${fold}
    done
fi

# ---------------------------------------------------------------------------
# Phase 1: HSL switches
#   Fix branch=main_only / pf=concat / ef=off so the *only* axis varying is HSL.
# ---------------------------------------------------------------------------
HSL_MODES=(off hyperedge_only incident_only delta_only hyperedge_incident full full_no_cl full_no_struct)

if [[ ${RUN_HSL} -eq 1 ]]; then
    for fold in ${FOLDS}; do
        banner "Phase 1 (HSL ablation) | fold=${fold}"
        for hsl in "${HSL_MODES[@]}"; do
            train_stage2 ${fold} ${hsl} main_only concat off
        done
    done
fi

# ---------------------------------------------------------------------------
# Phase 2: Branch ablation
#   Hold hsl=full, pf=concat, ef=off. Feature-fusion variants are deprecated.
# ---------------------------------------------------------------------------
if [[ ${RUN_BRANCH} -eq 1 ]]; then
    for fold in ${FOLDS}; do
        banner "Phase 2 (branch ablation) | fold=${fold}"
        # causal only
        train_stage2 ${fold} full main_only         concat off
        # causal + semantic (hierarchical fusion only, no event-level mix)
        train_stage2 ${fold} full main_with_support concat off
        # semantic only (causal branch replaced at pair classifier)
        train_stage2 ${fold} full_no_struct support_only concat off
    done
fi

# ---------------------------------------------------------------------------
# Phase 3: Deprecated feature-fusion sweep
#   Kept as an explicit guard so old habits do not silently re-enable it.
# ---------------------------------------------------------------------------
if [[ ${RUN_FUSION} -eq 1 ]]; then
    banner "RUN_FUSION=1 requested, but feature-fusion sweeps are deprecated and disabled."
fi

banner "Sweep complete. Logs: out/${DATASET}/seed-${SEED}/<mode-tag>/fold-X__<ts>.txt"
