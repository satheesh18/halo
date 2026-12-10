"""The bugfix GRPO training and eval on Modal: one 4x H200 container on the Halo hopper-1.3.0 image, with this
checkout overlaid on /workspace, running run_grpo.sh and run_eval.sh unchanged. Checkpoints land on the Modal volume
`halo-ckpts` under /vol/<RUN_ID>/checkpoint-<step>, so a failed Hub upload or a finished container loses nothing.

Setup, once: `pip install modal`, `modal setup`, `modal secret create hf-token HF_TOKEN=hf_...`.
Deploy from the checkout root (the overlay is `git archive HEAD`, so commit first), then start jobs; a started job runs
on its own, and its logs go to LOG_REPO under runs/<RUN_ID>:

    modal deploy competition/bugfix/jobs/modal_job.py
    python competition/bugfix/jobs/modal_job.py train RUN_ID=v3-full-2 LOG_REPO=you/halo-runs WATCH=300
    python competition/bugfix/jobs/modal_job.py evaluate TRAINED=/vol/v3-full-2/checkpoint-48 RUN_ID=eval-v3 \\
        LOG_REPO=you/halo-runs
    python competition/bugfix/jobs/modal_job.py upload SRC=/vol/v3-full-2/checkpoint-48 REPO=you/model-name

Each KEY=VALUE becomes the job's environment (DATA_REPO, TRAIN_ARGS, ...: see the two shell scripts); WALL_MINUTES
stops a training run at that wall time and keeps its finished checkpoints. Training is about 95 minutes and evaluation
about 20 on 4x H200, about $25 an hour with the CPU and memory below.
"""

import logging
import os
import shutil
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

import modal

logger = logging.getLogger(__name__)

APP_NAME = "halo-bugfix"
CHECKPOINTS = "/workspace/checkpoints/nemotron-lightning-bugfix-grpo"


def _overlay_tarball() -> str:
    repo = Path(__file__).resolve().parents[3]
    tarball = os.path.join(tempfile.mkdtemp(), "halo-work.tgz")
    subprocess.run(["git", "-C", str(repo), "archive", "--format=tar.gz", "-o", tarball, "HEAD"], check=True)
    return tarball


image = modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0").entrypoint([])
if modal.is_local():
    image = image.add_local_file(_overlay_tarball(), "/opt/halo-work.tgz", copy=True)
image = image.run_commands(
    "tar -xzf /opt/halo-work.tgz -C /workspace",
    # Built here once; the job scripts source it again and find it installed.
    "cd /workspace && bash -c 'source competition/bugfix/jobs/setup_vllm_venv.sh /tmp/prebuild'",
).env({"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})

app = modal.App(APP_NAME, image=image)
volume = modal.Volume.from_name("halo-ckpts", create_if_missing=True, version=2)
hf_token = modal.Secret.from_name("hf-token")
GPU_JOB = {
    "gpu": "H200:4",
    "cpu": 48,
    "memory": 384 * 1024,
    "ephemeral_disk": 800 * 1024,
    "secrets": [hf_token],
    "volumes": {"/vol": volume},
    "timeout": 3 * 3600,
    "retries": 0,
}


@app.function(**GPU_JOB)
def train(env: dict) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    os.environ.update(env)
    # WALL_MINUTES caps the spend: the run is stopped there and the checkpoints it saved are still kept.
    wall = float(env["WALL_MINUTES"]) * 60 if env.get("WALL_MINUTES") else None
    process = subprocess.Popen(
        ["bash", "competition/bugfix/jobs/run_grpo.sh"], cwd="/workspace", start_new_session=True
    )
    try:
        rc = process.wait(timeout=wall)
    except subprocess.TimeoutExpired:
        logger.info(f"stopping the run at WALL_MINUTES={env['WALL_MINUTES']}")
        os.killpg(process.pid, signal.SIGKILL)
        rc = process.wait()
    dest = f"/vol/{env['RUN_ID']}"
    for name in sorted(os.listdir(CHECKPOINTS)) if os.path.isdir(CHECKPOINTS) else []:
        # trainer_state.json is written last, so a checkpoint without it was cut off mid-save.
        if name.startswith("checkpoint-") and os.path.exists(f"{CHECKPOINTS}/{name}/trainer_state.json"):
            shutil.copytree(
                f"{CHECKPOINTS}/{name}",
                f"{dest}/{name}",
                dirs_exist_ok=True,
                ignore=shutil.ignore_patterns("optimizer*", "rng_state*", "*.pt"),
            )
            logger.info(f"saved {name} to {dest}")
    volume.commit()
    return rc


@app.function(**{**GPU_JOB, "timeout": 3600})  # the six scorings take about 20 minutes
def evaluate(env: dict) -> int:
    os.environ.update(env)
    return subprocess.run(["bash", "competition/bugfix/jobs/run_eval.sh"], cwd="/workspace").returncode


@app.function(cpu=8, memory=16 * 1024, secrets=[hf_token], volumes={"/vol": volume}, timeout=2 * 3600)
def upload(env: dict) -> str:
    """Push a checkpoint from the volume to a private Hub repo: weights, config and tokenizer, no resume state."""
    from huggingface_hub import create_repo, upload_folder  # noqa: PLC0415 (in the image, not needed to deploy)

    create_repo(env["REPO"], private=True, exist_ok=True)
    upload_folder(
        folder_path=env["SRC"],
        repo_id=env["REPO"],
        ignore_patterns=["optimizer*", "rng_state*", "*.pt", "resume_adapter*", "trainer_state.json"],
    )
    return f"uploaded {env['SRC']} to {env['REPO']}"


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    job, *pairs = sys.argv[1:]
    call = modal.Function.from_name(APP_NAME, job).spawn(dict(pair.split("=", 1) for pair in pairs))
    logger.info(f"started {job} {call.object_id}")
