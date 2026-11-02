"""Generate answers for a verified canonical 445-row evaluation split."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

from posttraining.sft.profiles import EASYDEL_VERSION, get_profile, parse_mesh, validate_vocab_parallelism


PROFILE_NAME = "gemma3-1b-pt-posttraining8k"
EXPECTED_VALIDATION_LOGICAL_SHA256 = "e838e48331c7358941e2d4690360d65d49b64f5f460ae83b8e2cdfaa885738d0"
EXPECTED_VALIDATION_ROWS = 445
EXPECTED_STEP = 236
GENERATION_VERSION = "gemma3-posttraining8k-answer-eval-v1"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation-parquet", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument("--tokenizer-dir", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--profile-name", default=PROFILE_NAME)
    parser.add_argument("--expected-checkpoint-step", type=int, default=EXPECTED_STEP)
    parser.add_argument("--learning-rate", type=float, required=True)
    parser.add_argument("--replica", type=int, required=True)
    parser.add_argument("--base-model", action="store_true")
    # Training uses TP=2, but Gemma 3 1B's local KV-head dimension becomes one
    # under that layout and eSurge's ragged kernel cannot shard it a second
    # time. Reshard the same checkpoint to FSDP=8/TP=1 for inference.
    parser.add_argument("--mesh", default="1,8,1,1,1")
    parser.add_argument("--max-model-length", type=int, default=32_768)
    parser.add_argument("--max-output-tokens", type=int, default=16_384)
    parser.add_argument("--max-num-seqs", type=int, default=8)
    parser.add_argument("--max-num-batched-tokens", type=int, default=1_024)
    parser.add_argument("--request-batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=1_234)
    parser.add_argument("--generation-version", default=GENERATION_VERSION)
    parser.add_argument("--expected-split", default="validation")
    parser.add_argument("--expected-rows", type=int, default=EXPECTED_VALIDATION_ROWS)
    parser.add_argument(
        "--expected-logical-sha256", default=EXPECTED_VALIDATION_LOGICAL_SHA256
    )
    parser.add_argument("--source-label", default="validation")
    parser.add_argument("--do-sample", action="store_true")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--repetition-penalty", type=float, default=1.0)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--end-index", type=int)
    return parser


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_hash(value: dict[str, Any]) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def write_manifest(path: Path, value: dict[str, Any]) -> None:
    output = dict(value)
    output["manifest_sha256"] = canonical_hash(output)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def load_completed(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    rows: dict[str, dict[str, Any]] = {}
    with path.open() as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"invalid generation JSONL at line {line_number}") from exc
            row_id = str(row["id"])
            if row_id in rows:
                raise RuntimeError(f"duplicate completed generation ID: {row_id}")
            rows[row_id] = row
    return rows


def output_text(output: Any) -> tuple[str, list[int], str | None]:
    completions = getattr(output, "outputs", None) or []
    if len(completions) != 1:
        raise RuntimeError(f"expected one completion, received {len(completions)}")
    completion = completions[0]
    candidates = (
        getattr(completion, "raw_text", None),
        getattr(output, "raw_accumulated_text", None),
        getattr(completion, "text", None),
        getattr(output, "accumulated_text", None),
    )
    text = next((value for value in candidates if isinstance(value, str) and value), "")
    token_ids = [int(token) for token in (getattr(completion, "token_ids", None) or [])]
    reason = getattr(completion, "finish_reason", None)
    if hasattr(reason, "value"):
        reason = reason.value
    return text, token_ids, None if reason is None else str(reason)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    profile = get_profile(args.profile_name)
    mesh = parse_mesh(args.mesh)
    validate_vocab_parallelism(profile.expected_vocab_size, mesh)
    if args.base_model:
        if args.checkpoint_dir is not None or args.learning_rate != 0 or args.replica != 0:
            raise RuntimeError("base-model mode requires no checkpoint and learning-rate/replica zero")
    else:
        if args.checkpoint_dir is None:
            raise RuntimeError("SFT generation requires --checkpoint-dir")
        if args.learning_rate not in (1.5e-5, 2.5e-5, 4e-5):
            raise RuntimeError(f"unexpected learning rate: {args.learning_rate}")
        if args.replica not in (1, 2):
            raise RuntimeError(f"unexpected replica: {args.replica}")
    if args.max_output_tokens < 1 or args.max_output_tokens >= args.max_model_length:
        raise RuntimeError("max-output-tokens must be positive and smaller than max-model-length")
    if args.request_batch_size < 1 or args.max_num_seqs < 1 or args.max_num_batched_tokens < 1:
        raise RuntimeError("batch and engine limits must be positive")
    if args.do_sample and args.temperature <= 0:
        raise RuntimeError("sampled decoding requires a positive temperature")
    if not args.do_sample and args.temperature != 0:
        raise RuntimeError("greedy decoding requires temperature=0")
    if args.repetition_penalty <= 0:
        raise RuntimeError("repetition-penalty must be positive")
    if not args.base_model:
        assert args.checkpoint_dir is not None
        if not (args.checkpoint_dir / "olmo3-sft-state.json").is_file():
            raise RuntimeError("checkpoint is missing its SFT state sidecar")
        sidecar = json.loads((args.checkpoint_dir / "olmo3-sft-state.json").read_text())
        if args.expected_checkpoint_step < 1:
            raise RuntimeError("expected-checkpoint-step must be positive")
        if (
            int(sidecar.get("step", -1)) != args.expected_checkpoint_step
            or sidecar.get("checkpoint_class") != "final"
        ):
            raise RuntimeError("answer evaluation requires the requested final checkpoint")
    observed_validation_sha = sha256_file(args.validation_parquet)

    import easydel as ed
    import jax
    import jax.numpy as jnp
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    if str(getattr(ed, "__version__", "")) != EASYDEL_VERSION:
        raise RuntimeError(f"requires EasyDeL {EASYDEL_VERSION}")
    if jax.device_count() != math.prod(mesh):
        raise RuntimeError(f"mesh {mesh} requires {math.prod(mesh)} devices, found {jax.device_count()}")
    if args.max_model_length != profile.sequence_length:
        raise RuntimeError("answer evaluation must retain the 32K training context")

    table = pq.read_table(
        args.validation_parquet,
        columns=["id", "dataset", "problem", "split"],
    )
    rows = table.to_pylist()
    if args.expected_rows < 1:
        raise RuntimeError("expected-rows must be positive")
    if len(rows) != args.expected_rows:
        raise RuntimeError(f"expected {args.expected_rows} source rows, found {len(rows)}")
    if any(row["split"] != args.expected_split for row in rows):
        raise RuntimeError(f"source parquet contains a row outside split {args.expected_split!r}")
    if len({str(row["id"]) for row in rows}) != len(rows):
        raise RuntimeError("validation source IDs are not unique")
    logical_payload = json.dumps(
        rows, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode()
    validation_logical_sha = hashlib.sha256(logical_payload).hexdigest()
    if validation_logical_sha != args.expected_logical_sha256:
        raise RuntimeError("source logical-content hash mismatch")
    full_rows = rows
    if args.start_index < 0 or args.start_index >= len(full_rows):
        raise RuntimeError(f"start-index must be between 0 and {len(full_rows) - 1}")
    end_index = len(full_rows) if args.end_index is None else args.end_index
    if end_index <= args.start_index or end_index > len(full_rows):
        raise RuntimeError(
            f"end-index must be greater than start-index and at most {len(full_rows)}"
        )
    rows = full_rows[args.start_index:end_index]
    if args.limit is not None:
        if not 1 <= args.limit <= len(rows):
            raise RuntimeError(f"limit must be between 1 and {len(rows)}")
        rows = rows[: args.limit]

    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer_dir,
        use_fast=True,
        trust_remote_code=False,
        local_files_only=True,
    )
    if int(tokenizer.pad_token_id) != 0 or int(tokenizer.eos_token_id) != 1:
        raise RuntimeError("unexpected Gemma tokenizer special-token IDs")
    if len(tokenizer) != 262_145:
        raise RuntimeError(f"unexpected tokenizer length: {len(tokenizer)}")
    end_of_turn_id = int(tokenizer.convert_tokens_to_ids("<end_of_turn>"))
    if end_of_turn_id == int(tokenizer.unk_token_id):
        raise RuntimeError("Gemma end-of-turn token is not atomic")
    prompts: dict[str, str] = {}
    for row in rows:
        rendered = tokenizer.apply_chat_template(
            [{"role": "user", "content": str(row["problem"])}],
            tokenize=False,
            add_generation_prompt=True,
        )
        # eSurge's tokenizer worker adds the tokenizer's BOS token. The pinned
        # template also renders a literal BOS, so remove that literal here to
        # reproduce the single-BOS training prompt rather than duplicating it.
        if not rendered.startswith(str(tokenizer.bos_token)):
            raise RuntimeError("Gemma generation prompt does not start with BOS")
        prompts[str(row["id"])] = rendered[len(str(tokenizer.bos_token)) :]
    prompt_lengths = {
        row_id: len(tokenizer.encode(prompt, add_special_tokens=True))
        for row_id, prompt in prompts.items()
    }
    if max(prompt_lengths.values()) + args.max_output_tokens > args.max_model_length:
        raise RuntimeError("a validation prompt leaves insufficient room for the configured output cap")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    generations_path = args.output_dir / "generations.jsonl"
    final_manifest_path = args.output_dir / "generation-manifest.json"
    existing_manifest = json.loads(final_manifest_path.read_text()) if final_manifest_path.exists() else None
    identity = {
        "version": 1,
        "generation_version": args.generation_version,
        "run_id": args.run_id,
        "learning_rate": args.learning_rate,
        "replica": args.replica,
        "checkpoint": "base" if args.base_model else str(args.checkpoint_dir.resolve()),
        "checkpoint_step": 0 if args.base_model else args.expected_checkpoint_step,
        "validation_parquet_sha256": observed_validation_sha,
        "validation_logical_sha256": validation_logical_sha,
        "validation_rows": len(full_rows),
        "validation_id_sha256": hashlib.sha256("\n".join(str(row["id"]) for row in full_rows).encode()).hexdigest(),
        "shard_start_index": args.start_index,
        "shard_end_index": end_index,
        "shard_rows": len(rows),
        "shard_id_sha256": hashlib.sha256("\n".join(str(row["id"]) for row in rows).encode()).hexdigest(),
        "mesh": list(mesh),
        "max_model_length": args.max_model_length,
        "max_output_tokens": args.max_output_tokens,
        "max_num_seqs": args.max_num_seqs,
        "max_num_batched_tokens": args.max_num_batched_tokens,
        "request_batch_size": args.request_batch_size,
        "seed": args.seed,
        "decoding": "sample" if args.do_sample else "greedy",
        "temperature": args.temperature,
        "top_p": 1.0,
        "top_k": 0,
        "stop_token_ids": [end_of_turn_id],
        "max_prompt_tokens": max(prompt_lengths.values()),
    }
    if args.do_sample:
        identity["do_sample"] = True
        identity["repetition_penalty"] = args.repetition_penalty
    if args.source_label != "validation" or args.expected_split != "validation":
        identity["source_label"] = args.source_label
        identity["source_split"] = args.expected_split
    if existing_manifest is not None:
        comparable = dict(existing_manifest)
        comparable.pop("manifest_sha256", None)
        for volatile in ("status", "completed_rows", "generations_sha256", "request_batch_size"):
            comparable.pop(volatile, None)
        comparable_identity = dict(identity)
        comparable_identity.pop("request_batch_size", None)
        if comparable != comparable_identity:
            raise RuntimeError("existing generation manifest has a different evaluation identity")

    completed = load_completed(generations_path)
    expected_ids = {str(row["id"]) for row in rows}
    if not set(completed) <= expected_ids:
        raise RuntimeError("generation JSONL contains an unexpected source ID")
    if len(completed) == len(rows):
        complete = dict(identity, status="complete", completed_rows=len(completed), generations_sha256=sha256_file(generations_path))
        write_manifest(final_manifest_path, complete)
        print(json.dumps(complete, sort_keys=True))
        return 0
    write_manifest(final_manifest_path, dict(identity, status="running", completed_rows=len(completed)))

    model = ed.AutoEasyDeLModelForCausalLM.from_pretrained(
        args.model_dir,
        dtype=jnp.bfloat16,
        param_dtype=jnp.bfloat16,
        auto_shard_model=True,
        sharding_axis_dims=mesh,
        sharding_axis_names=("dp", "fsdp", "ep", "tp", "sp"),
        config_kwargs=ed.EasyDeLBaseConfigDict(
            freq_max_position_embeddings=args.max_model_length,
            mask_max_position_embeddings=args.max_model_length,
            attn_mechanism=ed.AttentionMechanisms.RAGGED_PAGE_ATTENTION_V3,
            decode_attn_mechanism=ed.AttentionMechanisms.RAGGED_PAGE_ATTENTION_V3,
            attn_dtype=jnp.bfloat16,
            kvdtype=jnp.bfloat16,
        ),
    )
    training_config = ed.SFTConfig(
        model_name=profile.name,
        save_directory=str(args.output_dir.resolve()),
        total_batch_size=profile.target_tokens_per_update // profile.sequence_length,
        eval_batch_size=1,
        gradient_accumulation_steps=profile.gradient_accumulation_steps,
        num_train_epochs=profile.epochs,
        max_training_steps=args.expected_checkpoint_step,
        max_length=profile.sequence_length,
        learning_rate=args.learning_rate,
        learning_rate_end=0.0,
        scheduler="linear",
        warmup_steps=int(args.expected_checkpoint_step * profile.warmup_fraction),
        optimizer="adamw",
        extra_optimizer_kwargs={"b1": profile.adam_beta1, "b2": profile.adam_beta2},
        weight_decay=profile.weight_decay,
        clip_grad=profile.gradient_clip_norm,
        use_wandb=False,
        save_optimizer_state=False,
    )
    if args.base_model:
        model.eval()
        del training_config
    else:
        live_model = model
        state = ed.EasyDeLState.load_state(
            load_directory=str(args.checkpoint_dir),
            dtype=live_model.dtype,
            param_dtype=live_model.param_dtype,
            precision=live_model.precision,
            auto_shard_model=True,
            partition_axis=live_model.config.partition_axis,
            sharding_axis_names=live_model.config.sharding_axis_names,
            sharding_axis_dims=live_model.config.sharding_axis_dims,
            sharding_dcn_axis_dims=live_model.config.sharding_dcn_axis_dims,
            model_task=live_model.model_task,
            verbose=True,
            tx_template=training_config.get_tx_template(),
        )
        if int(jax.device_get(state.step)) != args.expected_checkpoint_step:
            raise RuntimeError(f"loaded checkpoint at unexpected step: {state.step}")
        model = state.model
        model.eval()
        del state, live_model, training_config
    gc.collect()

    engine = ed.eSurge(
        model=model,
        processor=tokenizer,
        dtype=jnp.bfloat16,
        max_model_len=args.max_model_length,
        max_num_seqs=args.max_num_seqs,
        max_num_batched_tokens=args.max_num_batched_tokens,
        hbm_utilization=0.85,
        page_size=128,
        enable_prefix_caching=True,
        auto_shard_model=False,
        sharding_axis_dims=mesh,
        extra_eos_token_ids=[end_of_turn_id],
        reasoning_parser=None,
        strict_context=True,
        prefer_preserve_prompt=True,
        auto_truncate_prompt=False,
        auto_cap_new_tokens=False,
        max_request_outputs=128,
    )
    sampling = ed.SamplingParams(
        n=1,
        temperature=args.temperature,
        top_p=1.0,
        top_k=0,
        repetition_penalty=args.repetition_penalty,
        seed=args.seed,
        max_tokens=args.max_output_tokens,
        stop_token_ids=[end_of_turn_id],
        skip_special_tokens=False,
        include_stop_str_in_output=False,
    )

    remaining = [row for row in rows if str(row["id"]) not in completed]
    try:
        with generations_path.open("a", encoding="utf-8") as stream:
            for start in range(0, len(remaining), args.request_batch_size):
                batch = remaining[start : start + args.request_batch_size]
                request_ids = [str(row["id"]) for row in batch]
                outputs = engine.generate(
                    [prompts[row_id] for row_id in request_ids],
                    sampling_params=sampling,
                    request_id=request_ids,
                    use_tqdm=True,
                )
                by_id = {str(output.request_id): output for output in outputs}
                if set(by_id) != set(request_ids):
                    raise RuntimeError("eSurge returned a different request-ID set")
                for row in batch:
                    row_id = str(row["id"])
                    output = by_id[row_id]
                    response, token_ids, finish_reason = output_text(output)
                    record = {
                        "id": row_id,
                        "dataset": str(row["dataset"]),
                        "prompt_token_count": prompt_lengths[row_id],
                        "response": response,
                        "generated_token_count": len(token_ids),
                        "generated_token_ids": token_ids,
                        "finish_reason": finish_reason,
                        "finished": bool(getattr(output, "finished", False)),
                    }
                    stream.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
                    completed[row_id] = record
                stream.flush()
                os.fsync(stream.fileno())
                write_manifest(
                    final_manifest_path,
                    dict(identity, status="running", completed_rows=len(completed)),
                )
    finally:
        for method_name in ("terminate", "shutdown", "close"):
            method = getattr(engine, method_name, None)
            if callable(method):
                method()
                break

    if len(completed) != len(rows):
        raise RuntimeError(f"generation completed {len(completed)} rows, expected {len(rows)}")
    final = dict(
        identity,
        status="complete",
        completed_rows=len(completed),
        generations_sha256=sha256_file(generations_path),
    )
    write_manifest(final_manifest_path, final)
    print(json.dumps(final, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
