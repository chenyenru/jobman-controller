#!/usr/bin/env python3
"""Download and verify one pinned native checkpoint to TPU-local disk."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import urllib.request
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download


ALLOW = [
    "model/**", "config.json", "generation_config.json", "metadata.json",
    "checkpoint_metadata.json", "_PUBLISHED.json", "PUBLISH-MANIFEST.json",
    "tensorstore_index.json", "model_structure.json", "olmo3-sft-state.json",
]
BASE_REPO = "allenai/Olmo-3-1025-7B"
BASE_REVISION = "a81bae42db3975be1671e27b9c9a56da1a9f980f"
TOKENIZER_FILES = (
    "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
)


def selected_name(name: str) -> bool:
    return any(
        name == pattern
        or (pattern.endswith("/**") and name.startswith(pattern[:-3] + "/"))
        for pattern in ALLOW
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--step", required=True, type=int, choices=(20, 40, 80))
    parser.add_argument("--root", required=True, type=Path)
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)

    filesystem = subprocess.check_output(["findmnt", "-T", str(args.root), "-n", "-o", "FSTYPE"], text=True).strip()
    if filesystem not in {"ext4", "xfs", "btrfs"}:
        raise RuntimeError("Hugging Face downloads must go to real local disk")
    req = urllib.request.Request("http://metadata.google.internal/computeMetadata/v1/instance/attributes/accelerator-type", headers={"Metadata-Flavor": "Google"})
    with urllib.request.urlopen(req, timeout=10) as response:
        if not response.read().strip():
            raise RuntimeError("checkpoint downloader must run on a TPU VM")

    # A successfully downloaded immutable revision is reusable offline. Do not
    # turn every evaluator restart into another 1,397-file Hub metadata burst.
    receipt_path = args.root / "model-manifest.json"
    model_path_file = args.root / "model-path"
    if receipt_path.is_file() and model_path_file.is_file():
        receipt = json.loads(receipt_path.read_text())
        snapshot = Path(model_path_file.read_text().strip())
        expected = args.root / "hf" / ("models--" + args.repo.replace("/", "--")) / "snapshots" / args.revision
        if (
            receipt.get("verified") is True
            and receipt.get("repo") == args.repo
            and receipt.get("revision") == args.revision
            and receipt.get("checkpoint_step") == args.step
            and snapshot == expected
            and all((snapshot / name).is_file() for name in (
                "config.json", "metadata.json", "olmo3-sft-state.json", *TOKENIZER_FILES
            ))
        ):
            # This is a local-disk cache only, never a gcsfuse traversal.
            model_bytes = sum(p.stat().st_size for p in (snapshot / "model").rglob("*") if p.is_file())
            sidecar = json.loads((snapshot / "olmo3-sft-state.json").read_text())
            if model_bytes == receipt["model_bytes"] and int(sidecar.get("step", -1)) == args.step:
                print(json.dumps({**receipt, "reused_verified_immutable_cache": True}, sort_keys=True))
                return 0

    info = HfApi().model_info(
        args.repo, revision=args.revision, files_metadata=True, token=False
    )
    if info.sha != args.revision:
        raise RuntimeError(f"revision mismatch: {info.sha} != {args.revision}")
    if info.private:
        raise RuntimeError("checkpoint must be public")
    selected = {
        sibling.rfilename: sibling
        for sibling in info.siblings
        if selected_name(sibling.rfilename)
    }
    if not selected or not any(name.startswith("model/") for name in selected):
        raise RuntimeError("published model tree is empty")

    needed = sum(int(s.size or 0) for s in selected.values())
    if shutil.disk_usage(args.root).free < needed + 2 * 1024**3 and not (args.root / "model-manifest.json").is_file():
        raise RuntimeError("insufficient local disk for checkpoint")
    snapshot = None
    for name in sorted(selected):
        downloaded = Path(hf_hub_download(
            repo_id=args.repo,
            filename=name,
            revision=args.revision,
            cache_dir=args.root / "hf",
            token=False,
        ))
        candidate = downloaded
        for _ in Path(name).parts:
            candidate = candidate.parent
        if snapshot is None:
            snapshot = candidate
        elif candidate != snapshot:
            raise RuntimeError("downloaded files resolved to different snapshots")
    if snapshot is None:
        raise RuntimeError("no model files downloaded")

    for name in TOKENIZER_FILES:
        source = Path(hf_hub_download(
            repo_id=BASE_REPO,
            filename=name,
            revision=BASE_REVISION,
            cache_dir=args.root / "hf-base",
            token=False,
        ))
        destination = snapshot / name
        if not destination.exists():
            destination.symlink_to(source)

    sidecar = json.loads((snapshot / "olmo3-sft-state.json").read_text())
    if int(sidecar.get("step", -1)) != args.step:
        raise RuntimeError("checkpoint sidecar step mismatch")
    expected_class = "final" if args.step == 118 else "permanent"
    if sidecar.get("checkpoint_class") != expected_class:
        raise RuntimeError("checkpoint class mismatch")

    model_bytes = sum(
        int(sibling.size or 0)
        for name, sibling in selected.items()
        if name.startswith("model/")
    )
    manifest = {
        "repo": args.repo,
        "revision": args.revision,
        "checkpoint_step": args.step,
        "model_bytes": model_bytes,
        "files": len(selected),
        "optimizer_downloaded": False,
        "verified": True,
    }
    (args.root / "model-path").write_text(str(snapshot) + "\n")
    (args.root / "hf-revision").write_text(args.revision + "\n")
    (args.root / "model-manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(manifest, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
