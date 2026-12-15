"""Push a prepared DatasetDict to Hugging Face Hub and pull it back to DATA_DIR."""

import argparse
import os
from pathlib import Path
import shutil

from datasets import DatasetDict, load_dataset, load_from_disk
from huggingface_hub import HfApi, hf_hub_download

from config import DATA_DIR
from data.validate_dataset import validate_dataset

_KNOWN_SPLITS = ("train", "validation", "test", "test_english")


def _resolve_hf_token(explicit_token=None):
    token = (explicit_token or os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN") or "").strip()
    return token or None


def _ensure_valid_dataset_dict(dataset_dict, label):
    if not isinstance(dataset_dict, DatasetDict):
        raise ValueError(
            f"{label}: expected a DatasetDict with train/validation/test splits, "
            f"got {type(dataset_dict).__name__}."
        )
    for split_name in ("train", "validation", "test"):
        if split_name not in dataset_dict:
            raise ValueError(
                f"{label}: missing required '{split_name}' split. Found: {list(dataset_dict.keys())}"
            )
    for split_name, split in dataset_dict.items():
        validate_dataset(split, f"{label}/{split_name}")


def push_prepared_dataset_to_hub(
    repo_id,
    data_dir=DATA_DIR,
    private=True,
    token=None,
    revision=None,
    max_shard_size="500MB",
    commit_message="Upload prepared Qwen3 Indic SFT dataset",
):
    """Validate DATA_DIR splits, push DatasetDict to HF Hub, and upload dataset_summary.json."""
    if not repo_id or not str(repo_id).strip():
        raise ValueError("repo_id is required (e.g. 'username/qwen3-indic-sft').")
    repo_id = str(repo_id).strip()
    data_path = Path(data_dir)
    if not (data_path / "dataset_dict.json").is_file():
        raise FileNotFoundError(
            f"No prepared dataset found at '{data_path}' (missing dataset_dict.json). "
            "Run `python -m data.prepare_dataset` first."
        )

    resolved_token = _resolve_hf_token(token)
    dataset_dict = load_from_disk(str(data_path))
    _ensure_valid_dataset_dict(dataset_dict, label=f"push({data_path})")

    print(
        f"[hub_sync] Pushing dataset from '{data_path}' to HF Hub '{repo_id}' "
        f"(private={private})...",
        flush=True,
    )
    for split_name, split in dataset_dict.items():
        print(
            f"  - {split_name}: {len(split):,} examples | columns={split.column_names}",
            flush=True,
        )

    dataset_dict.push_to_hub(
        repo_id=repo_id,
        private=private,
        token=resolved_token,
        revision=revision,
        max_shard_size=max_shard_size,
        commit_message=commit_message,
    )

    summary_path = data_path / "dataset_summary.json"
    if summary_path.is_file():
        api = HfApi(token=resolved_token)
        api.upload_file(
            path_or_fileobj=str(summary_path),
            path_in_repo="dataset_summary.json",
            repo_id=repo_id,
            repo_type="dataset",
            revision=revision,
            commit_message="Upload dataset_summary.json",
        )
        print("[hub_sync] Uploaded dataset_summary.json.", flush=True)

    print(
        f"[hub_sync] Push complete: https://huggingface.co/datasets/{repo_id}",
        flush=True,
    )
    return repo_id


def pull_prepared_dataset_from_hub(
    repo_id,
    output_dir=DATA_DIR,
    token=None,
    revision=None,
    cache_dir=None,
    force=False,
):
    """Download a prepared DatasetDict from HF Hub and save it to output_dir (load_from_disk format)."""
    if not repo_id or not str(repo_id).strip():
        raise ValueError("repo_id is required (e.g. 'username/qwen3-indic-sft').")
    repo_id = str(repo_id).strip()
    output_path = Path(output_dir)

    if not force and (output_path / "dataset_dict.json").is_file():
        print(
            f"[hub_sync] Prepared dataset already exists at '{output_path}'. "
            "Reusing local copy (pass --force to re-download).",
            flush=True,
        )
        return load_from_disk(str(output_path))

    resolved_token = _resolve_hf_token(token)
    print(
        f"[hub_sync] Pulling prepared dataset '{repo_id}' into '{output_path}'...",
        flush=True,
    )
    pulled = load_dataset(
        repo_id,
        revision=revision,
        cache_dir=cache_dir,
        token=resolved_token,
    )
    _ensure_valid_dataset_dict(pulled, label=f"pull({repo_id})")

    if (output_path / "dataset_dict.json").exists():
        for existing_dir in output_path.iterdir():
            if existing_dir.is_dir() and existing_dir.name in _KNOWN_SPLITS:
                shutil.rmtree(existing_dir)
        (output_path / "dataset_dict.json").unlink(missing_ok=True)
    output_path.mkdir(parents=True, exist_ok=True)
    pulled.save_to_disk(str(output_path))

    try:
        cached_summary = hf_hub_download(
            repo_id=repo_id,
            filename="dataset_summary.json",
            repo_type="dataset",
            revision=revision,
            cache_dir=cache_dir,
            token=resolved_token,
        )
        shutil.copy2(cached_summary, output_path / "dataset_summary.json")
    except Exception:
        pass

    print(f"[hub_sync] Saved pulled dataset to '{output_path.resolve()}':", flush=True)
    for split_name, split in pulled.items():
        print(
            f"  - {split_name}: {len(split):,} examples | columns={split.column_names}",
            flush=True,
        )
    return pulled


def main():
    parser = argparse.ArgumentParser(
        description="Push/pull prepared DatasetDicts between local DATA_DIR and Hugging Face Hub."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    push_p = sub.add_parser("push", help="Push prepared DATA_DIR dataset to HF Hub.")
    push_p.add_argument("--repo-id", required=True, help="HF dataset repo ID (e.g. user/my-dataset)")
    push_p.add_argument("--data-dir", default=DATA_DIR, help="Prepared local dataset directory")
    push_p.add_argument("--public", action="store_true", help="Create/update repo as public (default: private)")
    push_p.add_argument("--token", default=None, help="HF token (defaults to HF_TOKEN or cached login)")
    push_p.add_argument("--revision", default=None, help="Target branch/revision")
    push_p.add_argument("--max-shard-size", default="500MB", help="Max Parquet shard size (default: 500MB)")

    pull_p = sub.add_parser("pull", help="Pull prepared HF Hub dataset into local DATA_DIR.")
    pull_p.add_argument("--repo-id", required=True, help="HF dataset repo ID (e.g. user/my-dataset)")
    pull_p.add_argument("--output-dir", default=DATA_DIR, help="Destination local dataset directory")
    pull_p.add_argument("--token", default=None, help="HF token (defaults to HF_TOKEN or cached login)")
    pull_p.add_argument("--revision", default=None, help="Source branch/revision")
    pull_p.add_argument("--cache-dir", default=None, help="Optional HF datasets cache directory")
    pull_p.add_argument("--force", action="store_true", help="Re-download even if output_dir already exists")

    args = parser.parse_args()
    if args.command == "push":
        push_prepared_dataset_to_hub(
            repo_id=args.repo_id,
            data_dir=args.data_dir,
            private=not args.public,
            token=args.token,
            revision=args.revision,
            max_shard_size=args.max_shard_size,
        )
    elif args.command == "pull":
        pull_prepared_dataset_from_hub(
            repo_id=args.repo_id,
            output_dir=args.output_dir,
            token=args.token,
            revision=args.revision,
            cache_dir=args.cache_dir,
            force=args.force,
        )


if __name__ == "__main__":
    main()
