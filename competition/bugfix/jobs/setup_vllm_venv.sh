#!/usr/bin/env bash
# Build the vLLM 0.32.0 rollout server beside the Halo training image (public.ecr.aws/whitecircle/halo:hopper-1.3.0),
# the way Dockerfile.vllm does: its own venv, the pinned NCCL and Halo's server patches. Exports SENV, the env prefix
# every server command runs under. Usage (from /workspace): source competition/bugfix/jobs/setup_vllm_venv.sh <log dir>
OUT=${1:-/tmp/out}; mkdir -p $OUT
VENV=/opt/vllm
pip install -q uv 2>/dev/null || true
uv venv $VENV --python "$(command -v python3)"
uv pip install --python $VENV/bin/python "vllm==0.32.0" --torch-backend=cu130 2>&1 | tail -3
NCCL_V=$(python3 /workspace/docker/nccl_pin.py /workspace/uv.lock)
uv pip install --python $VENV/bin/python "nvidia-nccl-cu13==$NCCL_V" --no-deps 2>&1 | tail -2
mkdir -p /opt/vllm_patches /opt/halo /opt/nccl_compat/halo/weight_sync/transport
P=/workspace/docker/vllm/patches
cp $P/vllm_layerwise_reload_patch.py $P/vllm_weight_transfer_reinit_patch.py $P/vllm_reasoning_forced_end_patch.py \
   $P/vllm_thinking_budget_completion_patch.py $P/vllm_image_identity_patch.py $P/vllm_topp_split_guard_patch.py \
   $P/sitecustomize.py /opt/vllm_patches/
touch /opt/nccl_compat/halo/__init__.py /opt/nccl_compat/halo/weight_sync/__init__.py \
      /opt/nccl_compat/halo/weight_sync/transport/__init__.py
echo 'from vllm.distributed.device_communicators.pynccl_wrapper import *' \
  > /opt/nccl_compat/halo/weight_sync/transport/nccl_library.py
cp /workspace/docker/engine_source_patch.py $P/patch_vllm_source.py /opt/halo/
SENV="env -u PYTHONPATH -u VIRTUAL_ENV PYTHONPATH=/opt/vllm_patches:/opt/nccl_compat PATH=$VENV/bin:$PATH \
 VLLM_USE_V2_MODEL_RUNNER=1 VLLM_SERVER_DEV_MODE=1 VLLM_ENFORCE_STRICT_TOOL_CALLING=0 \
 VLLM_NCCL_SO_PATH=$VENV/lib/python3.12/site-packages/nvidia/nccl/lib/libnccl.so.2 NCCL_IB_DISABLE=1 NCCL_NET=Socket \
 NCCL_P2P_LEVEL=NVL"
export SENV VENV
$SENV $VENV/bin/python /opt/halo/patch_vllm_source.py > $OUT/patch_source.log 2>&1
echo "patch_vllm_source exit $?"
$SENV $VENV/bin/python -c "import vllm; print('vllm', vllm.__version__)"
