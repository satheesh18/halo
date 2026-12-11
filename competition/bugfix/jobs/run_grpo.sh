#!/usr/bin/env bash
# One 4x H200 container (HF Jobs, Modal or any node on the Halo hopper-1.3.0 image): two vLLM servers (TP=1) on
# GPUs 2 and 3, the GRPO trainer (EP=2) on GPUs 0 and 1. Run from the checkout at /workspace.
#   CONFIG     the recipe (default competition/bugfix/nemotron-lightning-bugfix-grpo-lora-ep2.yaml)
#   TRAIN_ARGS extra trainer flags, e.g. "--max_steps=2 --eval_on_start=false" for a smoke run
#   LOG_REPO   HF dataset repo to mirror logs to under runs/$RUN_ID (optional)
#   OUT_REPO   HF model repo for the final checkpoint (optional)
#   TINY=1     serve and train the tiny Lightning layout instead (a pipeline check in minutes)
#   GPU_MEMORY_UTILIZATION  the servers' share of GPU memory (default 0.88); MAX_NUM_SEQS caps their batch
#   WATCH=N    every N seconds, record py-spy stacks, `ray status` and GPU memory, and mirror the logs
set -uo pipefail
cd /workspace
CONFIG=${CONFIG:-competition/bugfix/nemotron-lightning-bugfix-grpo-lora-ep2.yaml}
MODEL=${MODEL:-nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16}
RUN_ID=${RUN_ID:-grpo}
OUT=/tmp/out; mkdir -p $OUT
exec > >(tee -a $OUT/job.log) 2>&1
OUTPUT_DIR=$(python3 -c "import yaml,sys; print(yaml.safe_load(open('$CONFIG'))['output_dir'])")

mirror() {  # copy logs (and completions) up while the run goes, so a killed job still leaves its record
  [ -n "${LOG_REPO:-}" ] || return 0
  mkdir -p $OUT/completions; cp -r $OUTPUT_DIR/completions/. $OUT/completions/ 2>/dev/null || true
  python3 - <<PY || true
from huggingface_hub import upload_folder
upload_folder(folder_path="$OUT", path_in_repo="runs/$RUN_ID", repo_id="$LOG_REPO", repo_type="dataset")
PY
}
trap mirror EXIT
set -x
nvidia-smi -L

source competition/bugfix/jobs/setup_vllm_venv.sh $OUT
if [ "${TINY:-0}" = 1 ]; then
  MODEL=/tmp/tinylight; MAX_MODEL_LEN=${MAX_MODEL_LEN:-16384}
  python3 tests/gpu/trainers/grpo/test_weight_push_exact.py --family nemotron_h --write-checkpoint $MODEL \
    > $OUT/download.log 2>&1
else
  python3 -c "from huggingface_hub import snapshot_download as s; print(s('$MODEL'))" > $OUT/download.log 2>&1
fi
echo "model exit $?"

# The dataset is fetched here, with the token, so the trainer can run without one (a private repo stays private).
DATA_DIR=/tmp/bugfix_data
python3 -c "from datasets import load_dataset; load_dataset('${DATA_REPO:-satheesh18/halo-bugfix-v3}').save_to_disk('$DATA_DIR')" \
  > $OUT/dataset.log 2>&1; echo "dataset exit $?"
RUN_CONFIG=/tmp/run_config.yaml  # the recipe, reading the dataset from disk (the CLI cannot override a list field)
python3 - <<PY
import yaml
config = yaml.safe_load(open("$CONFIG"))
config["dataset"] = ["$DATA_DIR"]
config["model_name_or_path"] = "$MODEL"
yaml.safe_dump(config, open("$RUN_CONFIG", "w"), sort_keys=False)
PY

# --- rollout servers ---
SERVER_PIDS=()
for i in 0 1; do
  CUDA_VISIBLE_DEVICES=$((i + 2)) $SENV $VENV/bin/vllm serve $MODEL --port $((8000 + i)) --dtype auto \
    --weight-transfer-config '{"backend":"nccl"}' --moe-backend triton --return-tokens-as-token-ids \
    --logprobs-mode processed_logprobs --enable-prefix-caching --mamba-ssm-cache-dtype float32 \
    --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser nemotron_v3 \
    --max-model-len ${MAX_MODEL_LEN:-40960} --gpu-memory-utilization ${GPU_MEMORY_UTILIZATION:-0.88} ${MAX_NUM_SEQS:+--max-num-seqs $MAX_NUM_SEQS} > $OUT/server$i.log 2>&1 &
  SERVER_PIDS+=($!)
done
# A server that dies while loading (a busy GPU, too little cache) ends the wait at once, not after 30 minutes.
for i in $(seq 1 360); do
  curl -sf localhost:8000/health >/dev/null && curl -sf localhost:8001/health >/dev/null && break
  for pid in "${SERVER_PIDS[@]}"; do kill -0 $pid 2>/dev/null || break 2; done
  sleep 5
done
curl -sf localhost:8000/health && curl -sf localhost:8001/health && echo SERVERS_UP \
  || { echo SERVERS_DOWN; tail -40 $OUT/server0.log $OUT/server1.log; exit 1; }

# --- trainer ---
if [ -n "${WATCH:-}" ]; then
  pip install -q py-spy 2>/dev/null || true
  ( while sleep $WATCH; do
      { date -u; nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
        ray status 2>&1 | head -30
        for pid in $(pgrep -f "environmental.py|ray::" | head -12); do
          echo "== $pid $(tr '\0' ' ' < /proc/$pid/cmdline | cut -c1-120)"; py-spy dump --pid $pid 2>&1 | head -60
        done; } >> $OUT/stacks.log 2>&1
      mirror
    done ) &
else
  ( while sleep 600; do mirror; done ) &
fi
# The trainer runs the policy's code in its sandbox: keep the Hub token out of its environment (the model is public
# and the dataset is already on disk). On a node that allows user namespaces, SANDBOX=bubblewrap confines it further.
command -v bwrap >/dev/null && bwrap --unshare-all --ro-bind / / true 2>/dev/null && echo "bubblewrap usable" \
  || echo "bubblewrap not usable here"
# One Ray instance for both ranks: each rank's ray.init joins it, where two ranks starting their own local
# instances at once can race (a worker that never registers, or an init that waits forever). Started with the
# trainer's environment, so the actors that run the policy's code hold no token either.
# Ray, gRPC and the BLAS pools size their threads by the host's CPU count; a job container's thread limit runs out
# long before that many workers and actors have started ("pthread_create failed: Resource temporarily unavailable").
export RAY_core_worker_num_server_call_thread=1 RAY_num_server_call_thread=2 RAY_worker_num_grpc_internal_threads=1 \
  RAY_num_grpc_internal_threads=2 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
echo "threads max $(cat /proc/sys/kernel/threads-max 2>/dev/null), pids.max $(cat /sys/fs/cgroup/pids.max 2>/dev/null), nproc $(nproc)"
HALO_SANDBOX_BACKEND=${SANDBOX:-local} env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN \
  ray start --head --num-cpus=${RAY_CPUS:-32} --num-gpus=0 --include-dashboard=false --disable-usage-stats \
  > $OUT/ray.log 2>&1
echo "ray start exit $?"
# The weight-transfer group joins the servers' NCCL over loopback sockets, as the servers run (SENV).
CUDA_VISIBLE_DEVICES=0,1 DIST_NCCL_TIMEOUT_MINUTES=60 HALO_SANDBOX_BACKEND=${SANDBOX:-local} \
  VLLM_GROUP_HOST=127.0.0.1 NCCL_IB_DISABLE=1 NCCL_NET=Socket \
  env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN torchrun --nproc_per_node=2 scripts/training/grpo/environmental.py $RUN_CONFIG ${TRAIN_ARGS:-} > $OUT/trainer.log 2>&1
echo "TRAINER_EXIT $?"
tail -60 $OUT/trainer.log
ls -la $OUTPUT_DIR

if [ -n "${OUT_REPO:-}" ]; then
  LAST=$(ls -d $OUTPUT_DIR/checkpoint-* 2>/dev/null | sort -t- -k2 -n | tail -1)
  [ -n "$LAST" ] && python3 - <<PY
from huggingface_hub import create_repo, upload_folder
create_repo("$OUT_REPO", private=True, exist_ok=True)
upload_folder(folder_path="$LAST", repo_id="$OUT_REPO", ignore_patterns=["optimizer*", "rng_state*", "*.pt"])
print("uploaded $LAST to $OUT_REPO")
PY
fi
