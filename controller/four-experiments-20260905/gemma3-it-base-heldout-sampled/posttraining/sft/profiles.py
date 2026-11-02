"""Immutable recipe definitions and upstream pins."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Any


EASYDEL_VERSION = "0.3.0"
# EasyDeL 0.3.0 built from the AfterPretraining fork: upstream 090a03b2 plus the
# two sliding-window fixes (correct prefill/decode KV trimming, and an integer
# window meaning an exact token count) and the two OLMo 3 RoPE fixes (per-layer
# RoPE routed by attention type, and HuggingFace YaRN rope_scaling accepted).
# The sliding-window pair is open upstream as #285/#286 against `vnext`; the
# OLMo 3 pair is fork-only. Move back to the PyPI wheel once they land in a
# release.
EASYDEL_SOURCE = "git+https://github.com/chenyenru/EasyDeL.git"
EASYDEL_REVISION = "0f1addd6112978eda1c7c1660c7c4e44dcb41e9d"
OLMO_CORE_REVISION = "b7e9671d7ea48af94838c4f124703c3ae36f0c70"
OPEN_INSTRUCT_REVISION = "d261000eb63611c18427239538ce54c19953d2a8"


@dataclass(frozen=True)
class SFTProfile:
    name: str
    model_family: str
    recipe_variant: str
    dataset_id: str
    dataset_revision: str
    expected_source_count: int
    model_id: str
    model_revision: str
    tokenizer_id: str
    tokenizer_revision: str
    sequence_length: int
    epochs: int
    target_tokens_per_update: int
    learning_rate: float
    warmup_fraction: float
    adam_beta1: float
    adam_beta2: float
    weight_decay: float
    gradient_clip_norm: float
    init_seed: int
    data_seed: int
    rolling_checkpoint_steps: int
    permanent_checkpoint_steps: int
    rolling_checkpoints_to_keep: int
    metrics_steps: int
    skip_rolling_samples: int
    skip_warmup_samples: int
    skip_sigma: float
    default_mesh: tuple[int, int, int, int, int]
    gradient_accumulation_steps: int
    lmhead_chunksize: int | None
    expected_vocab_size: int

    def as_manifest_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["default_mesh"] = list(self.default_mesh)
        return value


PUBLIC_PROFILE = SFTProfile(
    name="olmo3-7b-think-public",
    model_family="olmo3",
    recipe_variant="public-data-no-identity",
    dataset_id="allenai/Dolci-Think-SFT-7B",
    dataset_revision="72ec0fe32428bada1ec686a9168a0681eecd2094",
    expected_source_count=2_268_178,
    model_id="allenai/Olmo-3-1025-7B",
    model_revision="a81bae42db3975be1671e27b9c9a56da1a9f980f",
    tokenizer_id="allenai/Olmo-3-7B-Think-SFT",
    tokenizer_revision="6ff857587e040d6d523a3d5f3a56e918f5401d66",
    sequence_length=32_768,
    epochs=2,
    target_tokens_per_update=1_048_576,
    learning_rate=5e-5,
    warmup_fraction=0.03,
    adam_beta1=0.9,
    adam_beta2=0.95,
    weight_decay=0.0,
    gradient_clip_norm=1.0,
    init_seed=33_333,
    data_seed=34_521,
    rolling_checkpoint_steps=500,
    permanent_checkpoint_steps=1_000,
    rolling_checkpoints_to_keep=2,
    metrics_steps=10,
    skip_rolling_samples=128,
    skip_warmup_samples=64,
    skip_sigma=6.0,
    default_mesh=(8, 2, 1, 2, 1),
    gradient_accumulation_steps=2,
    lmhead_chunksize=None,
    expected_vocab_size=100_278,
)

SMOKE_PROFILE = replace(
    PUBLIC_PROFILE,
    name="olmo3-7b-think-smoke",
    recipe_variant="public-data-no-identity-non-parity-smoke",
    sequence_length=2_048,
    epochs=1,
    target_tokens_per_update=4_096,
    rolling_checkpoint_steps=1,
    permanent_checkpoint_steps=1,
    metrics_steps=1,
    default_mesh=(1, 2, 1, 2, 1),
    gradient_accumulation_steps=1,
)

OVERFIT_PROFILE = replace(
    SMOKE_PROFILE,
    name="olmo3-7b-think-overfit",
    recipe_variant="synthetic-two-example-overfit-test",
    expected_source_count=64,
    sequence_length=512,
    epochs=16,
    target_tokens_per_update=1_024,
    learning_rate=2e-4,
    rolling_checkpoint_steps=1_000,
    permanent_checkpoint_steps=1_000,
    rolling_checkpoints_to_keep=1,
)

POSTTRAINING8K_PROFILE = replace(
    PUBLIC_PROFILE,
    name="olmo3-7b-think-posttraining8k",
    recipe_variant="posttraining8k-think-canonical-v1-stratified95-5",
    dataset_id="dureduck/PostTraining8.8K",
    # The source revision is pinned by the regional canonicalization manifest;
    # preparation consumes its immutable local train.parquet rather than
    # reading the mutable Hub branch again.
    dataset_revision="7c2fb1da15cfdce5e536f614ed75df7aaf1df3fb",
    expected_source_count=8_447,
    epochs=2,
    target_tokens_per_update=262_144,
    learning_rate=2.5e-5,
    warmup_fraction=0.05,
    rolling_checkpoint_steps=50,
    permanent_checkpoint_steps=100,
    rolling_checkpoints_to_keep=1,
    metrics_steps=5,
    # On one v6e-8, favor parameter/optimizer sharding over data parallelism so
    # the full 32K activation footprint has enough HBM headroom.
    default_mesh=(1, 4, 1, 2, 1),
    # A v6e-8 cannot compile the 32K step with multiple sequences resident at
    # once.  One sequence x eight accumulation steps preserves the exact
    # eight-sequence / 262,144-token optimizer update.
    gradient_accumulation_steps=8,
    lmhead_chunksize=512,
)

POSTTRAINING98K_PROFILE = replace(
    POSTTRAINING8K_PROFILE,
    name="olmo3-7b-base-posttraining98k",
    recipe_variant="posttraining98k-preformatted-think-answer-no-normalization-v1",
    dataset_id="dureduck/PostTraining9.8k",
    dataset_revision="e714a7fec65d4548650cffe42fc5177fd266684f",
    expected_source_count=9_888,
    # The packed 9.8k mixture is only about 50 optimizer updates. Publish
    # recovery state frequently enough that Spot loss does not discard most
    # of the run; transport is direct to the private HF recovery repository.
    rolling_checkpoint_steps=10,
    permanent_checkpoint_steps=50,
    rolling_checkpoints_to_keep=1,
    # The exact 32K v6e-32 preflight showed that a 512-token LM-head chunk
    # exceeds per-chip HBM for OLMo 3 7B.  Keep the full sequence and global
    # batch unchanged, and reduce only this activation-heavy projection chunk.
    lmhead_chunksize=128,
)

GEMMA3_1B_PT_POSTTRAINING8K_PROFILE = replace(
    POSTTRAINING8K_PROFILE,
    name="gemma3-1b-pt-posttraining8k",
    model_family="gemma3",
    recipe_variant="posttraining8k-gemma3-1b-pt-canonical-v1-stratified95-5",
    model_id="google/gemma-3-1b-pt",
    model_revision="fcf18a2a879aab110ca39f8bffbccd5d49d8eb29",
    tokenizer_id="google/gemma-3-1b-pt",
    tokenizer_revision="fcf18a2a879aab110ca39f8bffbccd5d49d8eb29",
    # One canonical training example is 36,257 Gemma tokens and is explicitly
    # excluded instead of corrupting its final-answer tail by truncation.
    expected_source_count=8_446,
    expected_vocab_size=262_144,
)

GEMMA3_1B_PT_POSTTRAINING98K_PROFILE = replace(
    POSTTRAINING98K_PROFILE,
    name="gemma3-1b-pt-posttraining98k",
    model_family="gemma3",
    recipe_variant="posttraining98k-gemma3-1b-pt-preformatted-think-answer-no-normalization-v1",
    model_id="google/gemma-3-1b-pt",
    model_revision="fcf18a2a879aab110ca39f8bffbccd5d49d8eb29",
    tokenizer_id="google/gemma-3-1b-pt",
    tokenizer_revision="fcf18a2a879aab110ca39f8bffbccd5d49d8eb29",
    expected_vocab_size=262_144,
)

# Corrected Gemma 3 experiment: start from Google's instruction checkpoint and
# keep only one 32K packed sequence in each optimizer update. The previous PT
# run accumulated eight packed sequences, so hundreds of source documents were
# averaged into roughly fifty updates. This recipe keeps the proven 32K shape
# and document-isolated packing while increasing the optimization signal to
# hundreds of updates over three epochs.
GEMMA3_1B_IT_POSTTRAINING98K_PROFILE = replace(
    GEMMA3_1B_PT_POSTTRAINING98K_PROFILE,
    name="gemma3-1b-it-posttraining98k-smallbatch",
    recipe_variant=(
        "posttraining98k-gemma3-1b-it-preformatted-think-answer-"
        "no-normalization-one-packed-sequence-per-update-v1"
    ),
    model_id="google/gemma-3-1b-it",
    model_revision="dcc83ea841ab6100d6b47a070329e1ba4cf78752",
    tokenizer_id="google/gemma-3-1b-it",
    tokenizer_revision="dcc83ea841ab6100d6b47a070329e1ba4cf78752",
    epochs=3,
    target_tokens_per_update=32_768,
    learning_rate=5e-5,
    warmup_fraction=0.03,
    rolling_checkpoint_steps=50,
    permanent_checkpoint_steps=200,
    metrics_steps=5,
    gradient_accumulation_steps=1,
)


GEMMA3_1B_PT_MATH_PROFILE = replace(
    GEMMA3_1B_PT_POSTTRAINING8K_PROFILE,
    name="gemma3-1b-pt-math",
    recipe_variant="posttraining8k-gemma3-1b-pt-math-only-group-disjoint95-5",
    # The canonical Math train split has 4,625 rows. The same known 36K-token
    # row is explicitly excluded, leaving 4,624 usable training examples.
    expected_source_count=4_624,
    learning_rate=2.5e-5,
)

GEMMA4_E4B_POSTTRAINING8K_PROFILE = replace(
    POSTTRAINING8K_PROFILE,
    name="gemma4-e4b-posttraining8k",
    model_family="gemma4_text",
    recipe_variant="posttraining8k-gemma4-e4b-native-turns-16k-stratified95-5",
    model_id="google/gemma-4-E4B",
    model_revision="411aa17b749aa952df1359d2dcea73917a544d9a",
    tokenizer_id="google/gemma-4-E4B",
    tokenizer_revision="411aa17b749aa952df1359d2dcea73917a544d9a",
    # Seventy-five rows exceed 16K Gemma 4 tokens. They are explicitly
    # excluded so packing never removes a teacher trajectory's final answer.
    expected_source_count=8_372,
    sequence_length=16_384,
    epochs=2,
    target_tokens_per_update=131_072,
    learning_rate=1.5e-5,
    default_mesh=(1, 4, 1, 2, 1),
    gradient_accumulation_steps=8,
    lmhead_chunksize=256,
    expected_vocab_size=262_144,
)

PROFILES = {
    p.name: p
    for p in (
        PUBLIC_PROFILE,
        SMOKE_PROFILE,
        OVERFIT_PROFILE,
        POSTTRAINING8K_PROFILE,
        POSTTRAINING98K_PROFILE,
        GEMMA3_1B_PT_POSTTRAINING8K_PROFILE,
        GEMMA3_1B_PT_POSTTRAINING98K_PROFILE,
        GEMMA3_1B_IT_POSTTRAINING98K_PROFILE,
        GEMMA3_1B_PT_MATH_PROFILE,
        GEMMA4_E4B_POSTTRAINING8K_PROFILE,
    )
}


def get_profile(name: str) -> SFTProfile:
    try:
        return PROFILES[name]
    except KeyError as exc:
        raise ValueError(f"unknown profile {name!r}; choose one of {sorted(PROFILES)}") from exc


def parse_mesh(value: str) -> tuple[int, int, int, int, int]:
    try:
        mesh = tuple(int(part) for part in value.split(","))
    except ValueError as exc:
        raise ValueError("mesh must be five comma-separated positive integers") from exc
    if len(mesh) != 5 or any(axis < 1 for axis in mesh):
        raise ValueError("mesh must be five comma-separated positive integers: dp,fsdp,ep,tp,sp")
    return mesh  # type: ignore[return-value]


def validate_vocab_parallelism(vocab_size: int, mesh: tuple[int, int, int, int, int]) -> None:
    tp = mesh[3]
    if vocab_size % tp:
        raise ValueError(f"vocabulary size {vocab_size} is not divisible by tensor parallel size {tp}")
