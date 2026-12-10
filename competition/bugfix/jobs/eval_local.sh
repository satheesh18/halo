#!/usr/bin/env bash
# Score GGUF quantizations of the policy on one local GPU: llama.cpp's server holds each model in turn and the Halo
# image runs the same eval_env episodes as eval.sh against it, plus the MMLU-Pro regression sample. The numbers compare
# models quantized the same way; they are not the bf16 scores.
#   MODELS="base=/path/base.gguf v3=/path/v3.gguf" bash competition/bugfix/jobs/eval_local.sh
# Run from the checkout root. PAIRS, DATASET and NUM_EXAMPLES as in eval.sh; REGRESSION=path.jsonl (from
# make_regression_eval.py) adds the regression run, empty skips it. NP parallel slots, results under OUT/<name>/.
set -euo pipefail
MODELS=${MODELS:?set MODELS="name=path.gguf ..."}
DATASET=${DATASET:-satheesh18/halo-bugfix-eval-v4}
PAIRS=${PAIRS:-"0:test_fresh 0:hard 0:ood_humanevalplus 0:ood_quixbugs"}
REGRESSION=${REGRESSION:-}
NP=${NP:-16}; PORT=${PORT:-8100}; CTX_PER_SLOT=${CTX_PER_SLOT:-40960}
THINKING_BUDGET=${THINKING_BUDGET:-3072}  # the recipe's rollout_max_tokens less rollout_max_answer_tokens
LLAMA_IMAGE=${LLAMA_IMAGE:-ghcr.io/ggml-org/llama.cpp:full-cuda}
HALO_IMAGE=${HALO_IMAGE:-public.ecr.aws/whitecircle/halo:blackwell-1.3.0}
OUT=${OUT:-$HOME/halo-work/evals}
HF_CACHE=${HF_CACHE:-$HOME/.cache/huggingface}

halo() {
  # Capped so the episodes' test runs cannot exhaust the host. A host uid has no passwd entry in the image, so
  # getpass.getuser() reads USER instead.
  docker run --rm --network host --memory 48g --memory-swap 48g --pids-limit 4096 --cpus 24 \
    --user "$(id -u):$(id -g)" -e USER="$(id -un)" -e HOME=/tmp -e HF_HOME=/hf \
    -e TORCHINDUCTOR_CACHE_DIR=/tmp/inductor -v "$HF_CACHE":/hf \
    -v "$PWD":/workspace -w /workspace -v "$OUT":"$OUT" "$@"
}

for M in $MODELS; do
  NAME=${M%%=*}; GGUF=$(readlink -f "${M#*=}")
  mkdir -p "$OUT/$NAME"
  docker run -d --rm --name "llama-$NAME" --memory 40g --gpus all --network host -v "$(dirname "$GGUF")":/models:ro "$LLAMA_IMAGE" \
    --server -m "/models/$(basename "$GGUF")" --alias policy --host 127.0.0.1 --port "$PORT" -ngl 999 \
    -np "$NP" -c $((NP * CTX_PER_SLOT)) --jinja --reasoning-format deepseek --reasoning-budget "$THINKING_BUDGET" \
    > "$OUT/$NAME/server.cid"
  trap 'docker stop "llama-$NAME" >/dev/null 2>&1 || true' EXIT
  for _ in $(seq 1 120); do curl -sf "localhost:$PORT/health" >/dev/null && break; sleep 5; done
  curl -sf "localhost:$PORT/health" >/dev/null || { docker logs "llama-$NAME" | tail -40; exit 1; }
  halo -e BASE_URL="http://localhost:$PORT/v1" -e EVAL_OUT="$OUT/$NAME" -e PAIRS="$PAIRS" \
    -e NUM_EXAMPLES="${NUM_EXAMPLES:-0}" -e WORKERS="$NP" "$HALO_IMAGE" \
    bash competition/bugfix/eval.sh "$NAME" 0 "$DATASET"
  if [ -n "$REGRESSION" ]; then
    halo -v "$(readlink -f "$REGRESSION")":/data/regression.jsonl:ro "$HALO_IMAGE" \
      python scripts/environments/inference/eval_env.py --env_type exam_qa --dataset /data/regression.jsonl \
      --split train --context_fields choices --answer_field answer --group_by category --id_field question_id \
      --base_url "http://localhost:$PORT/v1" --model policy --num_examples 0 --max_workers "$NP" \
      --temperature 1.0 --max_tokens 6144 \
      --output_path "$OUT/$NAME/regression.json" --save_trajectories "$OUT/$NAME/regression.jsonl" \
      > "$OUT/$NAME/regression.log" 2>&1
    tail -30 "$OUT/$NAME/regression.log"
  fi
  docker logs "llama-$NAME" > "$OUT/$NAME/server.log" 2>&1 || true
  docker stop "llama-$NAME" >/dev/null
  trap - EXIT
done
