#!/usr/bin/env bash
# One 4x H200 container on the Halo hopper-1.3.0 image: score the base model and a trained one on the bugfix eval,
# three seeds each, one vLLM server per GPU. Run from the checkout at /workspace.
#   TRAINED    the trained checkpoint (Hub repo or path)
#   BASE       the base model (default the Lightning release)
#   DATA_REPO  the bugfix dataset (default satheesh18/halo-bugfix-v3); SPLIT (default test)
#   SEEDS      default "0 1 2"
#   SPLITS     default "test"; several splits are scored against one server per GPU
#   NUM_EXAMPLES  cap per split (default 0 = all)
#   LOG_REPO   HF dataset repo to upload the summaries and trajectories to, under runs/$RUN_ID (optional)
#   ONLY_TRAINED=1  score the trained model alone, on every GPU (its base numbers already exist)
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
[ "${ONLY_TRAINED:-0}" = 1 ] || BASE_DIR=$(python3 -c "from huggingface_hub import snapshot_download as s; print(s('$BASE'))")
if [ -d "$TRAINED" ]; then TRAINED_DIR=$TRAINED; else
  TRAINED_DIR=$(python3 -c "from huggingface_hub import snapshot_download as s; print(s('$TRAINED', ignore_patterns=['adapter*', '*.pt']))")
fi

# The GPUs are split evenly over the models, one server each; a model's (seed, split) pairs are spread over its
# servers largest first onto the least loaded, as the splits differ in size.
if [ "${ONLY_TRAINED:-0}" = 1 ]; then MODELS=("$TRAINED_DIR"); else MODELS=("$BASE_DIR" "$TRAINED_DIR"); fi
PER=$(( $(nvidia-smi -L | wc -l) / ${#MODELS[@]} ))
mapfile -t DEALS < <(python3 - "$DATA_DIR" "$PER" "${NUM_EXAMPLES:-0}" "$SEEDS" "${SPLITS:-test}" <<'PY'
import sys
from datasets import load_from_disk
data, per, cap, seeds, splits = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4].split(), sys.argv[5].split()
size = {p: min(len(load_from_disk(data)[p]), cap or 10**9) for p in splits}
bins = [[0, []] for _ in range(per)]
for seed, split in sorted(((s, p) for s in seeds for p in splits), key=lambda pair: -size[pair[1]]):
    load = min(bins, key=lambda b: b[0])
    load[0] += size[split]
    load[1].append(f"{seed}:{split}")
for _, pairs in bins:
    print(" ".join(pairs))
PY
)
PIDS=()
for m in "${!MODELS[@]}"; do
  for ((half = 0; half < PER; half++)); do
    g=$((PER * m + half)); MINE=${DEALS[$half]:-}
    [ -n "$MINE" ] || continue
    GPU=$g PORT=$((8100 + g)) SENV="$SENV" PAIRS="$MINE" env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN \
      bash competition/bugfix/eval.sh "${MODELS[$m]}" 0 "$DATA_DIR" &
    PIDS+=($!)
  done
done
# Wait on the scorings only: a bare `wait` (bash 5.2) also waits for the log's `tee`, which never ends, and hangs.
wait "${PIDS[@]}"
for f in $EVAL_OUT/*.summary.json; do echo "$f"; cat "$f"; done
