#!/usr/bin/env bash
# One 4x H200 container on the Halo hopper-1.3.0 image: score the base model and a trained one on the bugfix eval,
# three seeds each, one vLLM server per GPU. Run from the checkout at /workspace.
#   TRAINED    the trained checkpoint (Hub repo or path)
#   BASE       the base model (default the Lightning release)
#   DATA_REPO  the bugfix dataset (default satheesh18/halo-bugfix-v3); SPLIT (default test)
#   SEEDS      default "0 1 2"
#   LOG_REPO   HF dataset repo to upload the summaries and trajectories to, under runs/$RUN_ID (optional)
set -uo pipefail
cd /workspace
BASE=${BASE:-nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16}
TRAINED=${TRAINED:?trained checkpoint}
SEEDS=${SEEDS:-0 1 2}
RUN_ID=${RUN_ID:-eval}
export EVAL_OUT=/tmp/out; mkdir -p $EVAL_OUT
exec > >(tee -a $EVAL_OUT/job.log) 2>&1
upload() {
  [ -n "${LOG_REPO:-}" ] || return 0
  python3 -c "from huggingface_hub import upload_folder; upload_folder(folder_path='$EVAL_OUT', path_in_repo='runs/$RUN_ID', repo_id='$LOG_REPO', repo_type='dataset')" || true
}
trap upload EXIT
set -x
nvidia-smi -L
source competition/bugfix/jobs/setup_vllm_venv.sh $EVAL_OUT

# Fetched here, with the token; the evals run without one, so model-written code never sees it.
DATA_DIR=/tmp/bugfix_data
python3 -c "from datasets import load_dataset; load_dataset('${DATA_REPO:-satheesh18/halo-bugfix-v3}').save_to_disk('$DATA_DIR')"
BASE_DIR=$(python3 -c "from huggingface_hub import snapshot_download as s; print(s('$BASE'))")
if [ -d "$TRAINED" ]; then TRAINED_DIR=$TRAINED; else
  TRAINED_DIR=$(python3 -c "from huggingface_hub import snapshot_download as s; print(s('$TRAINED', ignore_patterns=['adapter*', '*.pt']))")
fi

# Jobs as "model seed", dealt round-robin over the four GPUs; each GPU runs its share in turn.
JOBS=(); for s in $SEEDS; do JOBS+=("$BASE_DIR $s" "$TRAINED_DIR $s"); done
PIDS=()
for g in 0 1 2 3; do
  (
    for ((k = g; k < ${#JOBS[@]}; k += 4)); do
      read -r M S <<< "${JOBS[$k]}"
      GPU=$g PORT=$((8100 + g)) SENV="$SENV" env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN \
        bash competition/bugfix/eval.sh "$M" "$S" "$DATA_DIR" "${SPLIT:-test}"
    done
  ) &
  PIDS+=($!)
done
# Wait on these four only: a bare `wait` (bash 5.2) also waits for the log's `tee`, which never ends, and hangs.
wait "${PIDS[@]}"
for f in $EVAL_OUT/*.summary.json; do echo "$f"; cat "$f"; done
