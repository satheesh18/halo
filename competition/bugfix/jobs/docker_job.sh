#!/usr/bin/env bash
# Run run_grpo.sh or run_eval.sh on any 4x H100/H200 machine with Docker and the NVIDIA runtime (a Brev or other cloud
# VM): the Halo hopper-1.3.0 image with this checkout at /workspace, job output and checkpoints under SCRATCH.
#   SCRATCH=/ephemeral/halo bash competition/bugfix/jobs/docker_job.sh train RUN_ID=v5-full DATA_REPO=... TRAIN_ARGS=...
#   SCRATCH=/ephemeral/halo bash competition/bugfix/jobs/docker_job.sh eval RUN_ID=eval-v5 TRAINED=... SEEDS="0 1 2"
# Each KEY=VALUE is passed to the job's environment (see the two scripts). HF_TOKEN comes from the caller's environment.
# GPUS picks the devices on a bigger machine (GPUS=4,5,6,7 runs an eval beside a training run on 0-3; default all).
# On 80 GB GPUs pass GPU_MEMORY_UTILIZATION=0.92 MAX_NUM_SEQS=256: the 61 GiB of weights leave the servers little
# cache, and vLLM refuses a batch cap (1024 by default) above the Mamba cache blocks it has room for.
# HF_CACHE, a host directory, holds the Hub and uv caches shared by the jobs (default one per job).
# Checkpoints land in $SCRATCH/<RUN_ID>/checkpoints, the job's logs in $SCRATCH/<RUN_ID>/out.
set -euo pipefail
JOB=${1:?train or eval}; shift
SCRATCH=${SCRATCH:?a directory on a large disk}
IMAGE=${IMAGE:-public.ecr.aws/whitecircle/halo:hopper-1.3.0}
case $JOB in
  train) SCRIPT=competition/bugfix/jobs/run_grpo.sh ;;
  eval) SCRIPT=competition/bugfix/jobs/run_eval.sh ;;
  *) echo "unknown job $JOB (train or eval)"; exit 1 ;;
esac
ENV_ARGS=(); RUN_ID=$JOB
for pair in "$@"; do
  ENV_ARGS+=(-e "$pair"); [[ $pair == RUN_ID=* ]] && RUN_ID=${pair#RUN_ID=}
done
RUN_DIR=$SCRATCH/$RUN_ID; mkdir -p "$RUN_DIR"/{checkpoints,out,hf,tmp}
HF_CACHE=${HF_CACHE:-$RUN_DIR/hf}; mkdir -p "$HF_CACHE"
docker run --rm --name "halo-$RUN_ID" --gpus "\"device=${GPUS:-all}\"" --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 \
  --shm-size=128g -e HF_TOKEN -e HF_HOME=/scratch/hf -e UV_CACHE_DIR=/scratch/hf/uv -e TMPDIR=/scratch/tmp \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "${ENV_ARGS[@]}" \
  -v "$PWD":/src:ro -v "$RUN_DIR":/scratch -v "$HF_CACHE":/scratch/hf "$IMAGE" bash -c "
    cp -a /src/. /workspace/ &&
    mkdir -p /workspace/checkpoints && ln -sfn /scratch/checkpoints /workspace/checkpoints/nemotron-lightning-bugfix-grpo &&
    ln -sfn /scratch/out /tmp/out &&
    bash $SCRIPT"
