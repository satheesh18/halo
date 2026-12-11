#!/usr/bin/env bash
# Score a model on the bugfix eval: serve it with vLLM 0.32.0 on one GPU, run held-out splits through the same
# environment and reward the training run uses, and print solve rate and tool calls per episode.
#   bash competition/bugfix/eval.sh <model or path> [seed] [dataset] [split]
# PAIRS="seed:split ..." runs several seeds and splits against one server; NUM_EXAMPLES caps each split (0 = all,
# rows are pre-shuffled, so the first N are a random sample).
# Run from the checkout root on the Halo hopper image; the vLLM venv is built on first use (jobs/setup_vllm_venv.sh).
set -euo pipefail
MODEL=${1:?model}; SEED=${2:-0}; DATASET=${3:-satheesh18/halo-bugfix-v3}; SPLIT=${4:-test}
PAIRS=${PAIRS:-"$SEED:$SPLIT"}
CONFIG=competition/bugfix/nemotron-lightning-bugfix-grpo-lora-ep2.yaml
OUT=${EVAL_OUT:-/tmp/bugfix-eval}; mkdir -p $OUT
NAME=$(echo "$MODEL" | tr '/' '_')
PORT=${PORT:-8100}
if [ -z "${BASE_URL:-}" ]; then
  [ -x /opt/vllm/bin/vllm ] || source competition/bugfix/jobs/setup_vllm_venv.sh $OUT >/dev/null
  SENV=${SENV:-"env -u PYTHONPATH -u VIRTUAL_ENV PYTHONPATH=/opt/vllm_patches:/opt/nccl_compat PATH=/opt/vllm/bin:$PATH"}
  CUDA_VISIBLE_DEVICES=${GPU:-0} $SENV /opt/vllm/bin/vllm serve "$MODEL" --served-model-name policy --port $PORT \
    --seed $SEED --moe-backend triton --mamba-ssm-cache-dtype float32 --enable-prefix-caching \
    --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser nemotron_v3 \
    --return-tokens-as-token-ids --max-model-len 40960 --gpu-memory-utilization ${GPU_MEMORY_UTILIZATION:-0.88} ${MAX_NUM_SEQS:+--max-num-seqs $MAX_NUM_SEQS} > $OUT/server_${NAME}_$PORT.log 2>&1 &
  SPID=$!; trap 'kill $SPID 2>/dev/null || true' EXIT
  for _ in $(seq 1 360); do curl -sf localhost:$PORT/health >/dev/null && break; sleep 5; done
  BASE_URL=http://localhost:$PORT/v1
fi
for PAIR in $PAIRS; do
  S=${PAIR%%:*}; P=${PAIR#*:}
  TAG=${NAME}__seed$S; [ "$P" = test ] || TAG=${NAME}__${P}__seed$S
  HALO_EVAL_EXTRA_BODY="{\"seed\": $S}" HALO_SANDBOX_BACKEND=${SANDBOX:-local} \
  python scripts/environments/inference/eval_env.py --training_config $CONFIG \
    --dataset "$DATASET" --split "$P" --context_fields files source_files hidden_tests test_command \
    --base_url "$BASE_URL" --model policy --num_examples ${NUM_EXAMPLES:-0} --max_workers ${WORKERS:-48} \
    --output_path $OUT/$TAG.json --save_trajectories $OUT/$TAG.jsonl > $OUT/eval_$TAG.log 2>&1
  python competition/bugfix/summarize_eval.py $OUT/$TAG.jsonl | tee $OUT/$TAG.summary.json
done
