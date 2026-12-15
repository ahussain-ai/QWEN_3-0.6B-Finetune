"""Load, inspect, filter, deduplicate, format, and sample English replay data."""

from collections import Counter, defaultdict
import gc
import hashlib
import json
from pathlib import Path
import random
import re

from datasets import Dataset, DatasetDict, concatenate_datasets, load_dataset
from huggingface_hub import HfApi

from data.selection import _fast_select

from data.validate_dataset import (
    build_assistant_only_labels,
    compute_batch_token_stats,
    has_non_empty_assistant,
)

_ROLE_MAP = {
    "system": "system",
    "human": "user",
    "user": "user",
    "gpt": "assistant",
    "assistant": "assistant",
    "model": "assistant",
    "bot": "assistant",
}

_DISALLOWED_TEMPLATE_TOKENS = ("<|im_start|>", "<|im_end|>", "<|endoftext|>")

_NON_ENGLISH_SOURCE_PATTERNS = (
    "translat",
    "wmt",
    "opus_paracrawl",
    "europarl",
    "pawsx",
    "xnli",
    "sqac",
    "catalonia",
    "flores",
    "wiki_cloze_ml",
    "wiki_cloze_mr",
    "hope_edi_malayalam",
)
_NON_ENGLISH_SOURCE_REGEX = re.compile(
    r"(?:^|_)(?:mickey_(?!en)|ted_(?!en)|pib_)|"
    r"(?:_|-)(?:ar|bn|de|es|fa|fi|fr|gl|gu|he|hi|ig|ja|kn|lo|ml|mr|or|pa|pl|pt|ro|ru|ta|te|tl|tr|ur|zh)(?:_|-|$)",
    re.IGNORECASE,
)

_CODE_SOURCE_KEYWORDS = (
    "code_alpaca",
    "code_search",
    "code_contest",
    "apps",
    "conala",
    "splash",
    "mbpp",
    "humaneval",
    "codeparrot",
    "sql",
)

_NON_LATIN_SCRIPT_REGEX = re.compile(
    r"[\u0370-\u03FF\u0400-\u052F\u0590-\u05FF\u0600-\u06FF"
    r"\u0900-\u0D7F\u0E00-\u0E7F\u3040-\u30FF\u4E00-\u9FFF\uAC00-\uD7AF]"
)

_CODE_SYNTAX_REGEX = re.compile(
    r"```|"
    r"(?:^|\n)\s*(?:def\s+\w+\s*\(|class\s+\w+\s*[:(]|from\s+\w+\s+import\s+|import\s+[\w.]+|"
    r"#include\s*<|function\s+\w+\s*\(|public\s+static\s+void|console\.log\(|System\.out\.|"
    r"CREATE\s+TABLE\s+|SELECT\s+.+\s+FROM\s+|<\?php|#!/usr/bin/)",
    re.MULTILINE,
)

_ENGLISH_STOPWORDS = frozenset({
    "the", "is", "are", "was", "were", "be", "been", "have", "has", "had",
    "do", "does", "did", "a", "an", "and", "or", "but", "if", "of", "to",
    "in", "for", "on", "with", "at", "by", "from", "that", "this", "it",
    "as", "not", "you", "your", "we", "they", "which", "what", "who",
})
_NON_ENGLISH_STOPWORDS = frozenset({
    "que", "les", "des", "une", "dans", "pour", "avec", "est", "sont", "sur",
    "der", "die", "das", "und", "nicht", "ein", "eine", "ist", "sind", "mit",
    "para", "como", "los", "las", "del", "por", "una", "con", "pero", "más",
    "não", "está", "como", "che", "della", "sono", "gli", "per",
})


def _try_load_parquet_fallback(source, cache_dir, load_all_shards, max_candidate_rows):
    """Load parquet shards directly when HF dataset card YAML metadata fails."""
    api = HfApi()
    repo_files = api.list_repo_files(source, repo_type="dataset")
    parquet_files = sorted(f for f in repo_files if f.endswith(".parquet"))
    if not parquet_files:
        raise RuntimeError(
            f"Dataset '{source}' failed dataset-card metadata parsing and has no .parquet shards. "
            "Verify the dataset repository or try an alternative verified English instruction dataset "
            "such as 'HuggingFaceH4/ultrachat_200k' or 'yahma/alpaca-cleaned'."
        )

    loaded_shards = []
    total_rows = 0
    for rel_path in parquet_files:
        uri = f"hf://datasets/{source}/{rel_path}"
        shard = load_dataset(
            "parquet",
            data_files={"train": uri},
            split="train",
            cache_dir=cache_dir,
        )
        loaded_shards.append(shard)
        total_rows += len(shard)
        if not load_all_shards and total_rows >= max_candidate_rows:
            break

    combined = (
        loaded_shards[0]
        if len(loaded_shards) == 1
        else concatenate_datasets(loaded_shards)
    )
    print(
        f"[english_replay] Loaded {len(loaded_shards)}/{len(parquet_files)} parquet shard(s) "
        f"directly from '{source}' ({len(combined):,} rows).",
        flush=True,
    )
    return combined


def load_english_dataset(
    source,
    config_name=None,
    split="train",
    cache_dir=None,
    load_all_shards=False,
    max_candidate_rows=80000,
):
    """Load an English dataset from disk or Hugging Face Hub and log its schema."""
    if not source:
        raise ValueError("ENGLISH_DATASET_SOURCE must not be empty.")
    if cache_dir:
        Path(cache_dir).mkdir(parents=True, exist_ok=True)

    lower = source.lower()
    try:
        if lower.endswith((".json", ".jsonl")):
            dataset = load_dataset(
                "json", data_files={"train": source}, split="train", cache_dir=cache_dir
            )
        elif lower.endswith(".parquet"):
            dataset = load_dataset(
                "parquet", data_files={"train": source}, split="train", cache_dir=cache_dir
            )
        else:
            try:
                dataset = load_dataset(
                    source, config_name, split=split, cache_dir=cache_dir
                )
            except TypeError as exc:
                # Some HF dataset cards (notably declare-lab/flan-mini) declare bare
                # `dtype: list` in README YAML, which raises TypeError in datasets>=4.
                if "list_()" not in str(exc):
                    raise
                print(
                    f"[english_replay] Dataset-card YAML schema incompatible with datasets "
                    f"({exc}); falling back to direct parquet shard loading.",
                    flush=True,
                )
                dataset = _try_load_parquet_fallback(
                    source, cache_dir, load_all_shards, max_candidate_rows
                )
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load English replay dataset '{source}' (split='{split}'): {exc}. "
            "Check connectivity/cache or switch QWEN_ENGLISH_DATASET_SOURCE to a verified "
            "alternative (e.g. 'yahma/alpaca-cleaned' or 'Open-Orca/OpenOrca')."
        ) from exc

    if len(dataset) == 0:
        raise ValueError(f"English replay dataset '{source}' is empty.")

    print(
        f"[english_replay] Inspected schema for '{source}': "
        f"rows={len(dataset):,}, columns={dataset.column_names}, features={dataset.features}",
        flush=True,
    )
    return dataset


def _extract_raw_messages(example):
    """Normalize supported source schemas into [{'role': ..., 'content': ...}] or None."""
    if "conversations" in example and isinstance(example["conversations"], list):
        raw_turns = example["conversations"]
        key_role = ("from", "role")
        key_text = ("value", "content")
    elif "messages" in example and isinstance(example["messages"], list):
        raw_turns = example["messages"]
        key_role = ("role", "from")
        key_text = ("content", "value")
    elif "instruction" in example and "output" in example:
        messages = []
        if example.get("system") is not None and str(example.get("system")).strip():
            messages.append({"role": "system", "content": str(example["system"]).strip()})
        user_text = str(example["instruction"] or "").strip()
        extra_in = str(example.get("input") or "").strip()
        if extra_in:
            user_text = f"{user_text}\n\n{extra_in}" if user_text else extra_in
        messages.append({"role": "user", "content": user_text})
        messages.append({"role": "assistant", "content": str(example["output"] or "").strip()})
        return messages
    elif "prompt" in example and ("response" in example or "completion" in example):
        reply_key = "response" if "response" in example else "completion"
        return [
            {"role": "user", "content": str(example["prompt"] or "").strip()},
            {"role": "assistant", "content": str(example[reply_key] or "").strip()},
        ]
    elif "question" in example and "answer" in example:
        return [
            {"role": "user", "content": str(example["question"] or "").strip()},
            {"role": "assistant", "content": str(example["answer"] or "").strip()},
        ]
    else:
        raise ValueError(
            "Unsupported English dataset schema. Expected 'conversations', 'messages', "
            "'instruction'+'output', 'prompt'+'response'/'completion', or 'question'+'answer'. "
            f"Found columns: {list(example.keys())}"
        )

    messages = []
    for turn in raw_turns:
        if not isinstance(turn, dict):
            return None
        raw_role = turn.get(key_role[0], turn.get(key_role[1], ""))
        raw_text = turn.get(key_text[0], turn.get(key_text[1], ""))
        if raw_role is None or raw_text is None:
            return None
        role = _ROLE_MAP.get(str(raw_role).strip().lower())
        if role is None:
            return None
        content = str(raw_text).strip()
        messages.append({"role": role, "content": content})
    return messages


def _is_valid_turn_structure(messages):
    """Require optional leading system turn + alternating non-empty user/assistant pairs."""
    if not messages:
        return False

    idx = 0
    if messages[0]["role"] == "system":
        if not messages[0]["content"]:
            return False
        idx = 1

    turns = messages[idx:]
    if len(turns) < 2 or len(turns) % 2 != 0:
        return False

    for pos, msg in enumerate(turns):
        expected_role = "user" if pos % 2 == 0 else "assistant"
        if msg["role"] != expected_role or not msg["content"]:
            return False
        if any(tok in msg["content"] for tok in _DISALLOWED_TEMPLATE_TOKENS):
            return False

    return has_non_empty_assistant(messages)


def normalize_english_example(example):
    """Convert one raw row into normalized messages + metadata, marking invalid rows."""
    messages = _extract_raw_messages(example)
    valid = messages is not None and _is_valid_turn_structure(messages)
    source_name = str(example.get("source") or example.get("task") or "unknown").strip()
    return {
        "messages": messages if valid else [],
        "english_source": source_name or "unknown",
        "_valid_schema": bool(valid),
    }


def is_english_conversation(messages, source_name=""):
    """Return True if metadata and text indicate English-only content."""
    src = (source_name or "").lower()
    if any(pat in src for pat in _NON_ENGLISH_SOURCE_PATTERNS):
        return False
    if _NON_ENGLISH_SOURCE_REGEX.search(src):
        return False

    combined = "\n".join(msg["content"] for msg in messages)
    if not combined:
        return False
    if _NON_LATIN_SCRIPT_REGEX.search(combined):
        return False

    non_ascii = sum(1 for ch in combined if ord(ch) > 127)
    if non_ascii > 15 and (non_ascii / len(combined)) > 0.03:
        return False

    words = re.findall(r"[A-Za-z]+", combined.lower())
    if len(words) >= 12:
        en_hits = sum(1 for w in words if w in _ENGLISH_STOPWORDS)
        non_en_hits = sum(1 for w in words if w in _NON_ENGLISH_STOPWORDS)
        if non_en_hits >= 3 and en_hits == 0:
            return False
        if non_en_hits > en_hits * 2 and non_en_hits >= 4:
            return False

    return True


def is_code_heavy_conversation(messages, source_name=""):
    """Exclude code-heavy examples since IndicAlign SFT targets general instruction/chat."""
    src = (source_name or "").lower()
    if any(kw in src for kw in _CODE_SOURCE_KEYWORDS):
        return True

    combined = "\n".join(msg["content"] for msg in messages)
    if _CODE_SYNTAX_REGEX.search(combined):
        return True

    lines = [line.strip() for line in combined.splitlines() if line.strip()]
    if len(lines) >= 4:
        code_like_lines = sum(
            1
            for line in lines
            if line.endswith((";", "{", "}"))
            or re.match(r"^(?:return|for|while|if|elif|else|const|let|var)\b", line)
        )
        if code_like_lines >= 3 and (code_like_lines / len(lines)) >= 0.4:
            return True

    return False


def is_suitable_conversation(messages):
    """Filter corrupted, echo, or punctuation-only assistant examples."""
    for msg in messages:
        text = msg["content"]
        if "\x00" in text or "\ufffd" in text:
            return False

    user_texts = [m["content"].strip().lower() for m in messages if m["role"] == "user"]
    asst_texts = [m["content"].strip() for m in messages if m["role"] == "assistant"]
    if not asst_texts:
        return False
    for asst in asst_texts:
        if not any(ch.isalnum() for ch in asst):
            return False
    if len(user_texts) == 1 and len(asst_texts) == 1 and user_texts[0] == asst_texts[0].lower():
        return False
    return True


def conversation_fingerprint(messages):
    """Return a deterministic canonical SHA-256 fingerprint for deduplication."""
    canonical = [
        (msg["role"], " ".join(str(msg["content"]).lower().split()))
        for msg in messages
    ]
    payload = json.dumps(canonical, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _source_bucket(source_name):
    src = (source_name or "unknown").lower()
    if src == "sharegpt":
        return "sharegpt"
    if "alpaca" in src:
        return "alpaca"
    if src.startswith("cot_") or "_cot" in src:
        return "cot"
    if any(k in src for k in ("glue/", "super_glue/", "mnli", "snli", "sentiment", "classification")):
        return "nlu"
    if any(k in src for k in ("squad", "qa", "drop", "quoref", "race", "trivia", "hotpot", "ropes")):
        return "qa"
    if any(k in src for k in ("summar", "xsum", "gigaword", "cnn_dailymail", "wiki_lingua")):
        return "summarization"
    if src.startswith("task"):
        return "natural_instructions"
    return "flan_other"


def sample_english_indices(dataset, target_count, strategy="stratified", seed=42):
    """Deterministically select up to target_count indices from a cleaned dataset."""
    total = len(dataset)
    if target_count <= 0 or target_count >= total:
        indices = list(range(total))
        rng = random.Random(seed)
        rng.shuffle(indices)
        return indices

    mode = (strategy or "stratified").strip().lower()
    rng = random.Random(seed)

    if mode in {"uniform", "random"}:
        indices = list(range(total))
        rng.shuffle(indices)
        return indices[:target_count]

    if mode != "stratified":
        raise ValueError(
            f"Unsupported ENGLISH_SAMPLING_STRATEGY={strategy!r}. "
            "Expected 'stratified' or 'uniform'."
        )

    buckets = defaultdict(list)
    sources = (
        dataset["english_source"]
        if "english_source" in dataset.column_names
        else ["unknown"] * total
    )
    for idx, src in enumerate(sources):
        buckets[_source_bucket(src)].append(idx)

    for bucket_indices in buckets.values():
        rng.shuffle(bucket_indices)

    # Round-robin across source buckets gives balanced task-family diversity
    # while remaining 100% deterministic for a fixed seed.
    selected = []
    bucket_names = sorted(buckets.keys())
    cursors = {name: 0 for name in bucket_names}
    while len(selected) < target_count:
        progressed = False
        for name in bucket_names:
            pos = cursors[name]
            if pos < len(buckets[name]):
                selected.append(buckets[name][pos])
                cursors[name] = pos + 1
                progressed = True
                if len(selected) >= target_count:
                    break
        if not progressed:
            break
    return selected


def validate_formatted_examples(dataset, tokenizer, enable_thinking=False, sample_count=3):
    """Inspect and assert formatting & assistant-only masking invariants before saving."""
    count = min(sample_count, len(dataset))
    if count == 0:
        raise ValueError("Cannot validate 0 formatted English replay examples.")

    for idx in range(count):
        messages = dataset[idx]["messages"]
        built = build_assistant_only_labels(
            messages, tokenizer, enable_thinking=enable_thinking
        )
        rendered = built["rendered"]
        input_ids = built["input_ids"]
        labels = built["labels"]

        if tokenizer.bos_token_id is not None and len(input_ids) >= 2:
            if input_ids[0] == tokenizer.bos_token_id and input_ids[1] == tokenizer.bos_token_id:
                raise ValueError(f"Duplicate BOS token detected in sample {idx}.")

        if rendered.count("<|im_start|>") != len(messages) or rendered.count("<|im_end|>") != len(messages):
            raise ValueError(f"Malformed chat template delimiters in sample {idx}.")

        masked = sum(1 for tok in labels if tok == -100)
        supervised = sum(1 for tok in labels if tok != -100)
        if masked == 0 or supervised == 0:
            raise ValueError(
                f"Invalid label mask in sample {idx}: masked={masked}, supervised={supervised}."
            )

        # Ensure first user/system header is masked.
        if labels[0] != -100:
            raise ValueError(f"Non-assistant prefix token was left unmasked in sample {idx}.")

    print(
        f"[english_replay] Verified Qwen3 formatting & assistant-only masking on {count} sample(s).",
        flush=True,
    )


def prepare_english_replay_dataset(
    source,
    output_dir,
    tokenizer,
    max_length=512,
    sample_count=10000,
    seed=42,
    sampling_strategy="stratified",
    config_name=None,
    split="train",
    cache_dir=None,
    batch_size=32,
    enable_thinking=False,
    load_all_shards=False,
    existing_fingerprints=None,
    test_holdout_count=500,
):
    """Run the full English replay curation pipeline and save separately to output_dir."""
    if sample_count <= 0:
        raise ValueError(f"ENGLISH_MAX_SAMPLES must be > 0, got {sample_count}.")

    raw_dataset = load_english_dataset(
        source=source,
        config_name=config_name,
        split=split,
        cache_dir=cache_dir,
        load_all_shards=load_all_shards,
        max_candidate_rows=max(sample_count * 8, 80000),
    )
    stage_counts = {
        "raw_loaded": len(raw_dataset),
        "after_schema_validation": 0,
        "after_english_filter": 0,
        "after_code_filter": 0,
        "after_suitability_filter": 0,
        "after_dedup": 0,
    }

    # Single-pass columnar curation avoids repeated Arrow row deserialization across 5 passes.
    pool_budget = max((sample_count + test_holdout_count) * 3, sample_count + test_holdout_count)
    curation_cap = pool_budget * 2 if load_all_shards else None
    seen = set(existing_fingerprints or ())
    curated_messages = []
    curated_sources = []
    col_names = raw_dataset.column_names
    batch_chunk = 2048
    for start in range(0, len(raw_dataset), batch_chunk):
        end = min(start + batch_chunk, len(raw_dataset))
        slice_dict = raw_dataset[start:end]
        row_count = end - start
        for idx in range(row_count):
            row = {col: slice_dict[col][idx] for col in col_names}
            messages = _extract_raw_messages(row)
            if messages is None or not _is_valid_turn_structure(messages):
                continue
            stage_counts["after_schema_validation"] += 1

            source_name = str(row.get("source") or row.get("task") or "unknown").strip() or "unknown"
            if not is_english_conversation(messages, source_name):
                continue
            stage_counts["after_english_filter"] += 1

            if is_code_heavy_conversation(messages, source_name):
                continue
            stage_counts["after_code_filter"] += 1

            if not is_suitable_conversation(messages):
                continue
            stage_counts["after_suitability_filter"] += 1

            fp = conversation_fingerprint(messages)
            if fp in seen:
                continue
            seen.add(fp)
            stage_counts["after_dedup"] += 1
            curated_messages.append(messages)
            curated_sources.append(source_name)
            if curation_cap is not None and len(curated_messages) >= curation_cap:
                break
        if curation_cap is not None and len(curated_messages) >= curation_cap:
            break

    deduped = Dataset.from_dict(
        {"messages": curated_messages, "english_source": curated_sources}
    )
    del raw_dataset, curated_messages, curated_sources, seen
    gc.collect()
    print(
        f"[english_replay] Stage 1 (schema): {stage_counts['raw_loaded']:,} -> {stage_counts['after_schema_validation']:,}\n"
        f"[english_replay] Stage 2 (English): {stage_counts['after_schema_validation']:,} -> {stage_counts['after_english_filter']:,}\n"
        f"[english_replay] Stage 3 (non-code): {stage_counts['after_english_filter']:,} -> {stage_counts['after_code_filter']:,}\n"
        f"[english_replay] Stage 4 (suitability): {stage_counts['after_code_filter']:,} -> {stage_counts['after_suitability_filter']:,}\n"
        f"[english_replay] Stage 5 (dedup): {stage_counts['after_suitability_filter']:,} -> {stage_counts['after_dedup']:,}",
        flush=True,
    )
    if len(deduped) == 0:
        raise ValueError("No valid English replay samples remain after curation and deduplication.")

    # Stage 6: Qwen3 tokenization, assistant-only masking & max_length filter
    # Pre-cap only if candidate pool is huge (> 3x needed) so tokenization stays fast.
    if len(deduped) > pool_budget:
        pre_indices = sample_english_indices(
            deduped, pool_budget, strategy=sampling_strategy, seed=seed
        )
        deduped = _fast_select(deduped, pre_indices)
        print(
            f"[english_replay] Pre-capped clean pool before tokenization: {len(deduped):,}",
            flush=True,
        )

    def _measure_batch(batch):
        total_toks, sup_toks, _ = compute_batch_token_stats(
            batch["messages"],
            tokenizer,
            enable_thinking=enable_thinking,
            max_length=max_length,
        )
        return {"total_tokens": total_toks, "supervised_tokens": sup_toks}

    measured = deduped.map(
        _measure_batch,
        batched=True,
        batch_size=max(batch_size, 256),
        desc="Tokenizing & masking English replay samples",
    )
    length_valid = measured.filter(
        lambda row: row["supervised_tokens"] > 0 and row["total_tokens"] <= max_length,
        desc=f"Filtering English samples > {max_length} tokens",
    )
    stage_counts["after_length_and_mask_filter"] = len(length_valid)
    print(
        f"[english_replay] Stage 6 (length <= {max_length} & assistant mask): "
        f"{stage_counts['after_dedup']:,} -> {stage_counts['after_length_and_mask_filter']:,}",
        flush=True,
    )
    if len(length_valid) == 0:
        raise ValueError("No valid English replay samples remain after filtering.")

    # Stage 7: Sample train pool (sample_count) + disjoint held-out test_english
    actual_train_count = min(sample_count, len(length_valid))
    train_indices = sample_english_indices(
        length_valid, actual_train_count, strategy=sampling_strategy, seed=seed
    )
    train_set = set(train_indices)
    remaining_indices = [i for i in range(len(length_valid)) if i not in train_set]

    columns_to_keep = ["messages", "english_source", "total_tokens", "supervised_tokens"]
    en_train = _fast_select(length_valid, train_indices).select_columns(columns_to_keep)
    validate_formatted_examples(en_train, tokenizer, enable_thinking=enable_thinking)

    split_dict = {"train": en_train}
    if remaining_indices and test_holdout_count > 0:
        rng = random.Random(seed)
        rng.shuffle(remaining_indices)
        en_test = _fast_select(
            length_valid,
            remaining_indices[: min(test_holdout_count, len(remaining_indices))],
        ).select_columns(columns_to_keep)
        split_dict["test"] = en_test

    en_dataset_dict = DatasetDict(split_dict)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    en_dataset_dict.save_to_disk(str(out_path))

    source_dist = Counter(_source_bucket(s) for s in en_train["english_source"])
    summary = {
        "source": source,
        "sampling_strategy": sampling_strategy,
        "seed": seed,
        "max_length": max_length,
        "requested_sample_count": sample_count,
        "saved_train_samples": len(en_train),
        "saved_test_samples": len(split_dict.get("test", [])),
        "train_total_tokens": int(sum(en_train["total_tokens"])),
        "train_supervised_tokens": int(sum(en_train["supervised_tokens"])),
        "multi_turn_train_samples": int(sum(1 for m in en_train["messages"] if len(m) > 2)),
        "source_bucket_distribution": dict(source_dist),
        "stage_counts": stage_counts,
    }
    (out_path / "english_replay_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(
        f"[english_replay] Saved English replay dataset to '{out_path}' | "
        f"train={len(en_train):,} (supervised_tokens={summary['train_supervised_tokens']:,}, "
        f"multi_turn={summary['multi_turn_train_samples']:,}) | "
        f"test={summary['saved_test_samples']:,}",
        flush=True,
    )
    return en_dataset_dict, summary
