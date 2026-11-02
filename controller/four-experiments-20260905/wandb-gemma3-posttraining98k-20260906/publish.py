from __future__ import annotations

import json
import os
from pathlib import Path

import wandb


ROOT = Path(__file__).resolve().parent
REPORT = json.loads((ROOT / "report.json").read_text())
RUN_ID = "gemma3-posttraining98k-c324ea6d"

run = wandb.init(
    project=os.environ.get("WANDB_PROJECT", "posttraining98k-sft"),
    entity=os.environ.get("WANDB_ENTITY") or None,
    id=RUN_ID,
    name="gemma3-1b-pt-posttraining98k-sft-seed0",
    resume="allow",
    anonymous=os.environ.get("WANDB_ANONYMOUS", "never"),
    job_type="sft-training",
    tags=["gemma3", "sft", "posttraining9.8k", "jax", "v6e-8"],
    config={
        "experiment_id": REPORT["experiment_id"],
        "jobman_run_id": REPORT["run_id"],
        "profile": REPORT["profile"],
        "base_model": REPORT["base_model"],
        "base_model_revision": REPORT["base_model_revision"],
        "dataset": REPORT["dataset"],
        "dataset_revision": REPORT["dataset_revision"],
        "normalization": REPORT["normalization"],
        "accelerator": REPORT["accelerator"],
        "zone": REPORT["zone"],
        "mesh": REPORT["mesh"],
        "transport": REPORT["transport"],
        "gcs_access": REPORT["gcs_access"],
    },
)

run.log({"optimizer_step": REPORT["optimizer_step"]}, step=REPORT["optimizer_step"])
run.summary.update({
    "status": REPORT["status"],
    "completed_at_utc": REPORT["completed_at_utc"],
    "final_optimizer_step": REPORT["optimizer_step"],
    "training_metrics_history_available": REPORT["training_metrics_history_available"],
    "public_model_url": REPORT["public_model_url"],
    "public_model_manifest_sha256": REPORT["public_model_manifest_sha256"],
    "recovery_checkpoint_repo": REPORT["recovery_checkpoint_repo"],
    "recovery_checkpoint_revision": REPORT["recovery_checkpoint_revision"],
})

artifact = wandb.Artifact(
    name="gemma3-1b-pt-posttraining98k-sft-provenance",
    type="training-provenance",
    description="Verified Jobman completion and Hugging Face publication provenance.",
    metadata={
        "jobman_run_id": REPORT["run_id"],
        "optimizer_step": REPORT["optimizer_step"],
        "public_model_manifest_sha256": REPORT["public_model_manifest_sha256"],
        "training_metrics_history_available": False,
    },
)
artifact.add_file(str(ROOT / "README.md"), name="README.md")
artifact.add_file(str(ROOT / "report.json"), name="report.json")
artifact.add_file(str(ROOT / "hf-publication.json"), name="hf-publication.json")
logged = run.log_artifact(artifact, aliases=["latest", "optimizer-step-50"])
logged.wait()
print(logged.qualified_name)
print(run.url)
run.finish()
