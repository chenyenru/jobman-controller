from pathlib import Path

import wandb


ROOT = Path(__file__).resolve().parent

run = wandb.init(
    project="qwen3vl-2b-geo3k",
    name="geo3k-recovery-report-20260906",
    job_type="artifact-publisher",
    config={
        "target_optimizer_steps": 248,
        "last_verified_optimizer_step": 36,
        "last_durable_optimizer_step": 20,
        "reward_trace_available": False,
    },
)

artifact = wandb.Artifact(
    name="qwen3vl-2b-geo3k-vanilla-jax-report",
    type="run-report",
    description=(
        "Verified recovery/progress report for the Qwen3-VL 2B Geo3K "
        "vanilla-JAX GRPO run. Reward values are explicitly marked unavailable."
    ),
    metadata={
        "last_verified_optimizer_step": 36,
        "last_durable_optimizer_step": 20,
        "reward_trace_available": False,
    },
)
artifact.add_file(str(ROOT / "PUBLIC_README.md"), name="README.md")
artifact.add_file(str(ROOT / "public_report.json"), name="report.json")

logged = run.log_artifact(
    artifact,
    aliases=["latest", "optimizer-step-36-observed"],
)
logged.wait()
print(logged.qualified_name)
print(run.url)
run.finish()
