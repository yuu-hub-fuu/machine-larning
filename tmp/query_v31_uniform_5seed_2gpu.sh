#!/usr/bin/env bash
set -euo pipefail

ROOT=/hy-tmp/NCHM-main
PY=/usr/local/miniconda3/envs/metion/bin/python
CONCEPTNET="$ROOT/data/conceptnet/conceptnet-assertions-5.7.0.csv.gz"
OUT_ROOT="$ROOT/out/query-v31-uniform-5seed"
SCORER="$ROOT/tmp/query_v31_uniform_5seed_score.py"
ABORT="$OUT_ROOT/ABORT"
EXPECTED_VERSION=stage2-checkpoint-v29-phasewise-warmup-quartereval
SEEDS=(41 43 44 45)
FOLDS=(1 2 3 4 5)

mkdir -p "$OUT_ROOT"
exec 9>"$OUT_ROOT/queue.lock"
if ! flock -n 9; then
    echo "another query-v31 queue owns the lock" >&2
    exit 20
fi
echo "$$" > "$OUT_ROOT/queue.pid"
rm -f "$ABORT" "$OUT_ROOT/COMPLETE"

abort_queue() {
    local message="$1"
    printf '%s %s\n' "$(date -Is)" "$message" | tee "$ABORT" >&2
    exit 30
}

gpu_has_compute_process() {
    local gpu="$1"
    nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null |
        grep -Eq '^[[:space:]]*[0-9]+'
}

artifact_for() {
    local seed="$1" fold="$2"
    local name="pesseed${seed}-fold${fold}-splitseed42-stage2seed${seed}-uniform-bodylr5e-7-headlr1e-4"
    printf '%s/pesseed-%s/fold-%s/perepoch_%s.pt\n' "$OUT_ROOT" "$seed" "$fold" "$name"
}

validate_one() {
    local seed="$1" fold="$2" artifact="$3"
    "$PY" "$SCORER" validate --seed "$seed" --fold "$fold" --artifact "$artifact"
}

run_one() {
    local task="$1" gpu="$2"
    local seed="${task%%:*}"
    local fold="${task##*:}"
    local name="pesseed${seed}-fold${fold}-splitseed42-stage2seed${seed}-uniform-bodylr5e-7-headlr1e-4"
    local out="$OUT_ROOT/pesseed-${seed}/fold-${fold}"
    local warm="$ROOT/load_model/pes_dev_i${seed}/fold-${fold}_seed-42.pth"
    local probs="$out/perepoch_${name}.pt"
    local launcher="$out/launcher.log"

    mkdir -p "$out"
    if [ -s "$probs" ]; then
        if validate_one "$seed" "$fold" "$probs" >> "$launcher" 2>&1; then
            echo "$(date -Is) SKIP valid seed=$seed fold=$fold artifact=$probs" | tee -a "$OUT_ROOT/history.log"
            return 0
        fi
        local archived="${probs}.incomplete.$(date +%Y%m%d_%H%M%S)"
        mv "$probs" "$archived"
        echo "$(date -Is) ARCHIVE incomplete seed=$seed fold=$fold path=$archived" | tee -a "$OUT_ROOT/history.log" "$launcher"
    fi
    test -s "$warm" || { echo "missing warm start: $warm" >&2; return 10; }
    if gpu_has_compute_process "$gpu"; then
        echo "owned GPU $gpu is occupied before dependency-authorized seed=$seed fold=$fold" >&2
        return 12
    fi

    echo "$(date -Is) START seed=$seed fold=$fold gpu=$gpu" | tee -a "$OUT_ROOT/history.log" "$launcher"
    echo "PROTOCOL split_seed=42 pes_seed=$seed stage2_seed=$seed uniform=True body_lr=5e-7 new_module_lr=1e-4 warmup=0.10 expert_epochs=1 evals_per_epoch=4" >> "$launcher"
    (
        cd "$ROOT"
        export CUDA_VISIBLE_DEVICES="$gpu"
        export PYTHONHASHSEED=0
        export PYTHONUNBUFFERED=1
        export TOKENIZERS_PARALLELISM=false
        export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128
        export LD_LIBRARY_PATH="/usr/local/miniconda3/envs/metion/lib:/usr/local/miniconda3/envs/metion/lib/python3.7/site-packages/torch/lib:${LD_LIBRARY_PATH:-}"
        exec "$PY" train.py \
            --dataset ecl \
            --fold "$fold" \
            --seed 42 \
            --stage2_init_seed "$seed" \
            --lr 1e-4 \
            --t_lr 5e-7 \
            --mlp_lr 1e-4 \
            --model_name "$ROOT/data/models/roberta-large" \
            --local_files_only True \
            --query_expert_framework True \
            --joint_from_pretrained True \
            --joint_share_encoder True \
            --joint_pes_init_checkpoint "$warm" \
            --query_freeze_warm_pes False \
            --freeze_pes False \
            --precompute_frozen_pes False \
            --joint_live_pair_budget 32 \
            --joint_pes_chunk_size 16 \
            --query_use_transfer True \
            --query_use_seal True \
            --query_use_aux True \
            --query_gate_mode moe \
            --query_gate_base_bias 0.0 \
            --query_gate_detach_margins True \
            --query_require_structural_support True \
            --query_gate_structural_features True \
            --query_two_stage_switch_epoch 1 \
            --query_phasewise_optimizer True \
            --query_expert_dropout 0.1 \
            --lambda_query_expert_aux 0.2 \
            --query_seal_threshold 0.5 \
            --no_coref_merge True \
            --support_graph_mode dual \
            --support_use_sentence_hyperedges True \
            --support_use_coref_hyperedges True \
            --support_use_participant_hyperedges True \
            --support_use_dependency_hyperedges True \
            --support_use_semantic_support True \
            --support_use_wordnet_similarity True \
            --support_wordnet_auto_download False \
            --support_use_conceptnet True \
            --conceptnet_path "$CONCEPTNET" \
            --conceptnet_causal_to_main False \
            --conceptnet_semantic_to_main False \
            --query_aux_use_conceptnet_causal True \
            --query_aux_conceptnet_threshold 0.25 \
            --hg_llm_causal_edges False \
            --hg_llm_semantic_support False \
            --support_use_llm_semantic False \
            --stage2_lr_cosine False \
            --stage2_lr_linear_warmup True \
            --stage2_warmup_ratio 0.10 \
            --stage2_evals_per_epoch 4 \
            --use_swa False \
            --stage2_tune_threshold False \
            --stage2_epoch_ensemble_start -1 \
            --prior_match_threshold False \
            --resume_stage2 False \
            --save_stage2_checkpoint False \
            --export_updated_roberta False \
            --export_updated_pes_pth False \
            --num_epoch 1 \
            --stage2_patience 10 \
            --stage2_probe_steps 0 \
            --stage2_batch_size 1 \
            --ecl_pair_sampling none \
            --use_stage2_cache True \
            --refresh_stage2_cache False \
            --stage2_require_pes_cache False \
            --stage2_cache_tag query-v31-uniform-5seed \
            --export_perepoch_probs "$probs" \
            --log "$out"
    ) >> "$launcher" 2>&1 &
    local train_pid=$!
    echo "$train_pid" > "$out/run.pid"
    echo "seed=$seed fold=$fold gpu=$gpu pid=$train_pid" > "$OUT_ROOT/active.gpu${gpu}"
    local status=0
    wait "$train_pid" || status=$?
    if [ "$status" -ne 0 ]; then
        echo "$(date -Is) FAIL seed=$seed fold=$fold gpu=$gpu pid=$train_pid status=$status" | tee -a "$OUT_ROOT/history.log" "$launcher" >&2
        return "$status"
    fi
    validate_one "$seed" "$fold" "$probs" >> "$launcher" 2>&1
    rm -f "$OUT_ROOT/active.gpu${gpu}"
    echo "$(date -Is) DONE seed=$seed fold=$fold gpu=$gpu pid=$train_pid" | tee -a "$OUT_ROOT/history.log" "$launcher"
}

run_wave() {
    local left="$1" right="${2:-}"
    run_one "$left" 0 &
    local pid0=$!
    local pid1=""
    if [ -n "$right" ]; then
        run_one "$right" 1 &
        pid1=$!
    fi
    local status0=0 status1=0
    wait "$pid0" || status0=$?
    if [ -n "$pid1" ]; then
        wait "$pid1" || status1=$?
    fi
    if [ "$status0" -ne 0 ] || [ "$status1" -ne 0 ]; then
        abort_queue "wave_failed left=$left status0=$status0 right=$right status1=$status1"
    fi
}

gpu_count="$(nvidia-smi -L | wc -l)"
[ "$gpu_count" -eq 2 ] || abort_queue "preflight expected exactly 2 GPUs, found $gpu_count"
if gpu_has_compute_process 0 || gpu_has_compute_process 1; then
    abort_queue "preflight found an existing compute process on an assigned GPU"
fi
test -s "$SCORER" || abort_queue "missing scorer $SCORER"
test -s "$CONCEPTNET" || abort_queue "missing ConceptNet file"
grep -q "$EXPECTED_VERSION" "$ROOT/nchm_train.py" || abort_queue "wrong nchm_train.py version"
grep -q -- '--query_phasewise_optimizer' "$ROOT/parameter.py" || abort_queue "missing phasewise optimizer flag"
for seed in 41 42 43 44 45; do
    for fold in 1 2 3 4 5; do
        test -s "$ROOT/load_model/pes_dev_i${seed}/fold-${fold}_seed-42.pth" ||
            abort_queue "missing warm PTH seed=$seed fold=$fold"
    done
done
for fold in 1 2 3 4 5; do
    seed42_artifact="$ROOT/out/query-v29-phasewarm-quarter-seed42/fold-${fold}/perepoch_pesseed42-fold${fold}-splitseed42-stage2seed42-bodylr5e-7-headlr1e-4.pt"
    validate_one 42 "$fold" "$seed42_artifact" >> "$OUT_ROOT/history.log" 2>&1 ||
        abort_queue "invalid reusable seed42 uniform artifact fold=$fold"
done

TASKS=()
for seed in "${SEEDS[@]}"; do
    for fold in "${FOLDS[@]}"; do
        TASKS+=("${seed}:${fold}")
    done
done

echo "$(date -Is) QUEUE_START split_seed=42 new_runs=20 reused_seed42=5 fixed_two_gpu_waves=True" | tee -a "$OUT_ROOT/history.log"
for ((index=0; index<${#TASKS[@]}; index+=2)); do
    run_wave "${TASKS[$index]}" "${TASKS[$((index + 1))]:-}"
done
"$PY" "$SCORER" final | tee -a "$OUT_ROOT/history.log"
touch "$OUT_ROOT/COMPLETE"
echo "$(date -Is) COMPLETE uniform_5seed_5fold total=25 new=20 reused=5" | tee -a "$OUT_ROOT/history.log"
