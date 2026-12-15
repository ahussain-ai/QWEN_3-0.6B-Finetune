"""Download, split, normalize, optionally merge English replay, filter, and save data."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import shutil

from datasets import DatasetDict, concatenate_datasets, load_dataset, load_from_disk

from config import (
    DATASET_CATEGORY_COLUMN,
    DATASET_CONFIGS,
    DATASET_CONFIG_FILE,
    DATASET_LANGUAGE_COLUMN,
    DATASET_MAP_BATCH_SIZE,
    DATASET_SOURCE,
    DATA_DIR,
    ENABLE_THINKING,
    ENGLISH_DATASET_CACHE_DIR,
    ENGLISH_DATASET_CONFIG,
    ENGLISH_DATASET_SOURCE,
    ENGLISH_DATASET_SPLIT,
    ENGLISH_LOAD_ALL_SHARDS,
    ENGLISH_MAX_SAMPLES,
    ENGLISH_OUTPUT_DIR,
    ENGLISH_REPLAY_RATIO,
    ENGLISH_REPLAY_RATIO_MODE,
    ENGLISH_SAMPLING_STRATEGY,
    ENGLISH_SEED,
    INDIC_ALIGN_INCLUDE_ROMANIZED,
    INDIC_ALIGN_MAX_ROWS_PER_CONFIG,
    INDIC_ALIGN_STREAM_BUFFER,
    INDIC_DATA_DIR,
    INDIC_LANGUAGES,
    MAX_LENGTH,
    MODEL_NAME,
    PAD_TOKEN_ID,
    SAMPLES_PER_LANGUAGE_PER_CATEGORY,
    SPLIT_SEED,
)
from data.english_replay import (
    _source_bucket,
    conversation_fingerprint,
    prepare_english_replay_dataset,
)
from data.indic_align import (
    is_indic_align_source,
    load_indic_align_dataset,
)
from data.selection import (
    detect_metadata_column,
    ensure_language_category_columns,
    filter_and_sample_by_language_and_category,
    has_english_quota_override,
    load_dataset_selection_config,
)
from data.validate_dataset import (
    build_assistant_only_labels,
    compute_batch_token_stats,
    load_tokenizer,
)

_ROLE_MAP = {
    "system": "system",
    "human": "user",
    "user": "user",
    "gpt": "assistant",
    "assistant": "assistant",
    "model": "assistant",
}


def _load_source_dataset(source, config_name=None, split="train"):
    lower = source.lower()
    if lower.endswith((".json", ".jsonl")):
        return load_dataset("json", data_files={"train": source}, split="train")
    if lower.endswith(".parquet"):
        return load_dataset("parquet", data_files={"train": source}, split="train")
    return load_dataset(source, config_name, split=split)


def _normalize_example(example):
    """Convert common chat/instruction schemas into [{'role': ..., 'content': ...}]."""
    if "messages" in example and isinstance(example["messages"], list):
        messages = [
            {
                "role": _ROLE_MAP.get(str(msg.get("role", "")).lower(), str(msg.get("role", ""))),
                "content": str(msg.get("content", "")),
            }
            for msg in example["messages"]
            if isinstance(msg, dict)
        ]
        return {"messages": messages}

    if "conversations" in example and isinstance(example["conversations"], list):
        messages = [
            {
                "role": _ROLE_MAP.get(
                    str(turn.get("from", turn.get("role", ""))).lower(),
                    str(turn.get("from", turn.get("role", ""))),
                ),
                "content": str(turn.get("value", turn.get("content", ""))),
            }
            for turn in example["conversations"]
            if isinstance(turn, dict)
        ]
        return {"messages": messages}

    if "instruction" in example and "output" in example:
        messages = []
        if example.get("system"):
            messages.append({"role": "system", "content": str(example["system"])})
        user_text = str(example["instruction"])
        if example.get("input"):
            user_text = f"{user_text}\n\n{example['input']}"
        messages.append({"role": "user", "content": user_text})
        messages.append({"role": "assistant", "content": str(example["output"])})
        return {"messages": messages}

    if "prompt" in example and ("response" in example or "completion" in example):
        reply_key = "response" if "response" in example else "completion"
        messages = [
            {"role": "user", "content": str(example["prompt"])},
            {"role": "assistant", "content": str(example[reply_key])},
        ]
        return {"messages": messages}

    raise ValueError(
        "Unsupported dataset schema. Expected one of: 'messages', 'conversations', "
        "'instruction'+'output', or 'prompt'+'response'/'completion'. "
        f"Found columns: {list(example.keys())}"
    )


def _normalize_batch(batch):
    """Batched wrapper around _normalize_example for fast Arrow dataset normalization."""
    keys = list(batch.keys())
    size = len(batch[keys[0]]) if keys else 0
    return {
        "messages": [
            _normalize_example({key: batch[key][idx] for key in keys})["messages"]
            for idx in range(size)
        ]
    }


def _compute_rendered_stats(batch, tokenizer, enable_thinking, max_length=None):
    lengths, supervised_counts, has_assistant = compute_batch_token_stats(
        batch["messages"],
        tokenizer,
        enable_thinking=enable_thinking,
        max_length=max_length,
    )
    return {
        "_token_length": lengths,
        "_supervised_tokens": supervised_counts,
        "_has_assistant": has_assistant,
    }


def _split_90_5_5(dataset, seed):
    if "language" in dataset.column_names:
        by_lang = defaultdict(list)
        for idx, lang in enumerate(dataset["language"]):
            by_lang[lang].append(idx)
        if len(by_lang) > 1 and all(len(idxs) >= 20 for idxs in by_lang.values()):
            train_parts, val_parts, test_parts = [], [], []
            for lang in sorted(by_lang.keys()):
                sub = dataset.select(by_lang[lang])
                s1 = sub.train_test_split(test_size=0.10, seed=seed)
                s2 = s1["test"].train_test_split(test_size=0.50, seed=seed)
                train_parts.append(s1["train"])
                val_parts.append(s2["train"])
                test_parts.append(s2["test"])
            return DatasetDict({
                "train": concatenate_datasets(train_parts).shuffle(seed=seed),
                "validation": concatenate_datasets(val_parts).shuffle(seed=seed),
                "test": concatenate_datasets(test_parts).shuffle(seed=seed),
            })

    split_1 = dataset.train_test_split(test_size=0.10, seed=seed)
    split_2 = split_1["test"].train_test_split(test_size=0.50, seed=seed)
    return DatasetDict({
        "train": split_1["train"],
        "validation": split_2["train"],
        "test": split_2["test"],
    })


def _prepare_splits(
    splits,
    label_prefix,
    tokenizer,
    max_length,
    batch_size,
    enable_thinking,
    language_column="language",
    category_column="category",
):
    prepared = DatasetDict()
    for split_name, split in splits.items():
        before = len(split)
        split_with_meta = ensure_language_category_columns(
            split,
            language_column=language_column,
            category_column=category_column,
            default_language="indic",
            default_category="default",
        )
        langs = list(split_with_meta["language"])
        cats = list(split_with_meta["category"])
        normalized = split_with_meta.map(
            _normalize_batch,
            batched=True,
            batch_size=max(batch_size, 1024),
            remove_columns=split_with_meta.column_names,
            desc=f"Normalizing schema ({label_prefix} {split_name})",
        )
        normalized = normalized.add_column("language", langs).add_column("category", cats)
        measured = normalized.map(
            lambda batch: _compute_rendered_stats(
                batch, tokenizer, enable_thinking, max_length=max_length
            ),
            batched=True,
            batch_size=max(batch_size, 256),
            desc=f"Measuring chat-template lengths ({label_prefix} {split_name})",
        )
        after_non_empty = sum(measured["_has_assistant"])
        filtered = measured.filter(
            lambda batch: [
                has_asst and sup_tok > 0 and tok_len <= max_length
                for has_asst, sup_tok, tok_len in zip(
                    batch["_has_assistant"],
                    batch["_supervised_tokens"],
                    batch["_token_length"],
                )
            ],
            batched=True,
            batch_size=1024,
            desc=f"Filtering empty/overlong examples ({label_prefix} {split_name})",
        )
        if len(filtered) == 0:
            raise ValueError(
                f"No examples remain in {label_prefix} {split_name} after filtering."
            )
        max_remaining = max(filtered["_token_length"])
        prepared[split_name] = (
            filtered.rename_column("_token_length", "total_tokens")
            .rename_column("_supervised_tokens", "supervised_tokens")
            .select_columns(
                ["messages", "language", "category", "total_tokens", "supervised_tokens"]
            )
        )
        print(
            f"[{label_prefix}] {split_name}: before={before}, "
            f"after_non_empty={after_non_empty}, "
            f"after_length={len(prepared[split_name])} "
            f"(max_tokens={max_remaining})"
        )
    return prepared


def _load_or_prepare_indic(
    indic_data_dir,
    source,
    tokenizer,
    max_length,
    batch_size,
    enable_thinking,
    selection_cfg=None,
    include_romanized=False,
    stream_buffer=2.5,
    max_rows_per_config=INDIC_ALIGN_MAX_ROWS_PER_CONFIG,
):
    """Load existing IndicAlign DatasetDict untouched, or build it from source."""
    selection_cfg = selection_cfg or {}
    languages = selection_cfg.get("languages")
    samples_per_lang_cat = selection_cfg.get("samples_per_language_per_category")
    language_column = selection_cfg.get("language_column", "language")
    category_column = selection_cfg.get("category_column", "category")
    has_selection = bool(
        languages is not None
        or samples_per_lang_cat is not None
    )

    indic_path = Path(indic_data_dir) if indic_data_dir else None
    if indic_path is not None and (indic_path / "dataset_dict.json").exists():
        print(f"Loading existing IndicAlign dataset from '{indic_path}'...")
        existing = load_from_disk(str(indic_path))
        prepared = DatasetDict()
        split_scales = {"train": 0.90, "validation": 0.05, "test": 0.05}
        selection_stats = {}
        for split_name in ("train", "validation", "test"):
            if split_name not in existing:
                raise ValueError(
                    f"Existing IndicAlign directory '{indic_path}' is missing '{split_name}' split."
                )
            split = existing[split_name]
            if has_selection:
                if languages is not None and detect_metadata_column(
                    split.column_names, language_column, ("language", "lang", "language_code")
                ) is None:
                    raise ValueError(
                        f"Existing IndicAlign directory '{indic_path}' ({split_name}) has no "
                        f"'{language_column}' column for language filtering. Rebuild from source "
                        "by clearing or overriding QWEN_INDIC_DATA_DIR."
                    )
                split, split_stats = filter_and_sample_by_language_and_category(
                    split,
                    languages=languages,
                    samples_per_lang_cat=samples_per_lang_cat,
                    language_column=language_column,
                    category_column=category_column,
                    seed=SPLIT_SEED,
                    label=f"indic/{split_name}",
                    quota_scale=split_scales[split_name],
                )
                selection_stats[split_name] = split_stats
            else:
                split = ensure_language_category_columns(
                    split,
                    language_column=language_column,
                    category_column=category_column,
                    default_language="indic",
                    default_category="default",
                )

            cols = set(split.column_names)
            if "total_tokens" in cols and "supervised_tokens" in cols:
                prepared[split_name] = split.select_columns(
                    ["messages", "language", "category", "total_tokens", "supervised_tokens"]
                )
            elif "input_ids" in cols and "labels" in cols:
                # Verify first row matches active Qwen3 tokenizer before reusing precomputed counts.
                sample_built = build_assistant_only_labels(
                    split[0]["messages"], tokenizer, enable_thinking=enable_thinking
                )
                if list(split[0]["input_ids"]) == sample_built["input_ids"]:
                    split = split.map(
                        lambda batch: {
                            "total_tokens": [len(x) for x in batch["input_ids"]],
                            "supervised_tokens": [
                                sum(1 for tok in y if tok != -100) for y in batch["labels"]
                            ],
                        },
                        batched=True,
                        batch_size=max(batch_size, 256),
                        desc=f"Counting Indic supervised tokens ({split_name})",
                    )
                    prepared[split_name] = split.select_columns(
                        ["messages", "language", "category", "total_tokens", "supervised_tokens"]
                    )
                else:
                    measured = split.map(
                        lambda batch: _compute_rendered_stats(
                            batch, tokenizer, enable_thinking
                        ),
                        batched=True,
                        batch_size=batch_size,
                        desc=f"Re-measuring Indic supervised tokens ({split_name})",
                    )
                    prepared[split_name] = (
                        measured.rename_column("_token_length", "total_tokens")
                        .rename_column("_supervised_tokens", "supervised_tokens")
                        .select_columns(
                            ["messages", "language", "category", "total_tokens", "supervised_tokens"]
                        )
                    )
            else:
                measured = split.map(
                    lambda batch: _compute_rendered_stats(
                        batch, tokenizer, enable_thinking
                    ),
                    batched=True,
                    batch_size=batch_size,
                    desc=f"Measuring Indic supervised tokens ({split_name})",
                )
                prepared[split_name] = (
                    measured.rename_column("_token_length", "total_tokens")
                    .rename_column("_supervised_tokens", "supervised_tokens")
                    .select_columns(
                        ["messages", "language", "category", "total_tokens", "supervised_tokens"]
                    )
                )
            print(
                f"[indic] {split_name}: examples={len(prepared[split_name]):,}, "
                f"supervised_tokens={sum(prepared[split_name]['supervised_tokens']):,}"
            )
        return prepared, (selection_stats or None)

    print("Loading primary Indic dataset...")
    if is_indic_align_source(source):
        eff_max_rows = max_rows_per_config
        if eff_max_rows is None and samples_per_lang_cat is None:
            eff_max_rows = 0
        indic_dataset = load_indic_align_dataset(
            repo_id=source,
            configs=selection_cfg.get("configs"),
            languages=languages,
            samples_per_lang_cat=samples_per_lang_cat,
            include_romanized=include_romanized,
            buffer_multiplier=stream_buffer,
            tokenizer=tokenizer,
            max_length=max_length,
            enable_thinking=enable_thinking,
            max_rows_per_config=eff_max_rows,
        )
    else:
        indic_dataset = _load_source_dataset(source)
    print("Original Indic dataset:", len(indic_dataset))

    indic_dataset, source_selection_stats = filter_and_sample_by_language_and_category(
        indic_dataset,
        languages=languages,
        samples_per_lang_cat=samples_per_lang_cat,
        language_column=language_column,
        category_column=category_column,
        seed=SPLIT_SEED,
        label="indic",
    )

    indic_raw_splits = _split_90_5_5(indic_dataset, SPLIT_SEED)
    print("\nIndic split distribution:")
    for split_name, split in indic_raw_splits.items():
        print(split_name.title() + ":", len(split))
        if "language" in split.column_names:
            print("Language distribution:", Counter(split["language"]))

    prepared = _prepare_splits(
        indic_raw_splits,
        "indic",
        tokenizer,
        max_length,
        batch_size,
        enable_thinking,
        language_column="language",
        category_column="category",
    )
    return prepared, source_selection_stats


def select_english_by_supervised_tokens(
    indic_train,
    english_train,
    target_token_ratio,
):
    """Select English replay rows so T_en / (T_indic + T_en) matches target_token_ratio.

    Formula:
        T_en_target = T_indic * r / (1 - r)
    where T_indic is total supervised assistant tokens in IndicAlign train and
    r is target_token_ratio in (0, 1).
    """
    if target_token_ratio <= 0.0:
        return english_train.select(range(0)), 0
    if target_token_ratio >= 1.0:
        raise ValueError(
            f"ENGLISH_REPLAY_RATIO must be in [0, 1), got {target_token_ratio}."
        )

    indic_supervised = int(sum(indic_train["supervised_tokens"]))
    if indic_supervised <= 0:
        raise ValueError("IndicAlign train split has 0 supervised tokens.")

    target_en_tokens = indic_supervised * target_token_ratio / (1.0 - target_token_ratio)
    en_sup_list = list(english_train["supervised_tokens"])
    cumulative = 0
    chosen_count = 0
    for idx, sup_toks in enumerate(en_sup_list):
        if cumulative >= target_en_tokens:
            break
        diff_before = abs(cumulative - target_en_tokens)
        diff_after = abs((cumulative + sup_toks) - target_en_tokens)
        if chosen_count == 0 or diff_after <= diff_before:
            cumulative += sup_toks
            chosen_count = idx + 1
        else:
            break

    if cumulative < target_en_tokens * 0.9:
        print(
            f"Warning: English replay pool ({len(english_train):,} rows, "
            f"{sum(en_sup_list):,} supervised tokens) is smaller than target "
            f"{target_en_tokens:,.0f} supervised tokens for ratio {target_token_ratio:.2%}. "
            f"Achieved {cumulative / (indic_supervised + cumulative):.2%} without duplicating rows.",
            flush=True,
        )

    return english_train.select(range(chosen_count)), int(cumulative)


def _tag_domain(split, domain_label):
    updated = split
    if "domain" in updated.column_names:
        updated = updated.remove_columns(["domain"])
    updated = updated.add_column("domain", [domain_label] * len(updated))

    if "language" not in updated.column_names:
        default_lang = "en" if domain_label == "english" else "indic"
        updated = updated.add_column("language", [default_lang] * len(updated))
    if "category" not in updated.column_names:
        if domain_label == "english" and "english_source" in updated.column_names:
            categories = [_source_bucket(s) for s in updated["english_source"]]
        else:
            categories = ["default"] * len(updated)
        updated = updated.add_column("category", categories)

    return updated.select_columns(
        ["messages", "domain", "language", "category", "total_tokens", "supervised_tokens"]
    )


def _count_lang_cat(split):
    counts = Counter(zip(split["language"], split["category"]))
    return {f"{lang}::{cat}": count for (lang, cat), count in sorted(counts.items())}


def prepare_dataset(
    source=DATASET_SOURCE,
    indic_data_dir=INDIC_DATA_DIR,
    output_dir=DATA_DIR,
    model_name=MODEL_NAME,
    max_length=MAX_LENGTH,
    batch_size=DATASET_MAP_BATCH_SIZE,
    enable_thinking=ENABLE_THINKING,
    english_source=ENGLISH_DATASET_SOURCE,
    english_config=ENGLISH_DATASET_CONFIG,
    english_split=ENGLISH_DATASET_SPLIT,
    english_ratio=ENGLISH_REPLAY_RATIO,
    english_ratio_mode=ENGLISH_REPLAY_RATIO_MODE,
    english_max_samples=ENGLISH_MAX_SAMPLES,
    english_seed=ENGLISH_SEED,
    english_sampling_strategy=ENGLISH_SAMPLING_STRATEGY,
    english_cache_dir=ENGLISH_DATASET_CACHE_DIR,
    english_output_dir=ENGLISH_OUTPUT_DIR,
    english_load_all_shards=ENGLISH_LOAD_ALL_SHARDS,
    dataset_config_file=DATASET_CONFIG_FILE,
    languages=None,
    samples_per_lang_cat=None,
    language_column=None,
    category_column=None,
    dataset_configs=None,
    include_romanized=INDIC_ALIGN_INCLUDE_ROMANIZED,
    indic_align_stream_buffer=INDIC_ALIGN_STREAM_BUFFER,
    indic_align_max_rows_per_config=INDIC_ALIGN_MAX_ROWS_PER_CONFIG,
):
    if english_ratio_mode != "supervised_tokens":
        raise ValueError(
            f"Unsupported ENGLISH_REPLAY_RATIO_MODE={english_ratio_mode!r}. "
            "Expected 'supervised_tokens'."
        )

    selection_cfg = load_dataset_selection_config(
        dataset_config_file=dataset_config_file,
        languages=languages,
        samples_per_lang_cat=samples_per_lang_cat,
        language_column=language_column,
        category_column=category_column,
        configs=dataset_configs,
        fallback_languages=INDIC_LANGUAGES,
        fallback_samples_per_lang_cat=SAMPLES_PER_LANGUAGE_PER_CATEGORY,
        fallback_language_column=DATASET_LANGUAGE_COLUMN,
        fallback_category_column=DATASET_CATEGORY_COLUMN,
        fallback_configs=DATASET_CONFIGS,
    )

    tokenizer = load_tokenizer(model_name, expected_pad_token_id=PAD_TOKEN_ID)
    print("Tokenizer loaded:", model_name)
    print("Vocabulary size:", len(tokenizer))

    indic_prepared, indic_selection_stats = _load_or_prepare_indic(
        indic_data_dir=indic_data_dir,
        source=source,
        tokenizer=tokenizer,
        max_length=max_length,
        batch_size=batch_size,
        enable_thinking=enable_thinking,
        selection_cfg=selection_cfg,
        include_romanized=include_romanized,
        stream_buffer=indic_align_stream_buffer,
        max_rows_per_config=(
            indic_align_max_rows_per_config
            if selection_cfg.get("samples_per_language_per_category") is not None
            or indic_align_max_rows_per_config != INDIC_ALIGN_MAX_ROWS_PER_CONFIG
            else 0
        ),
    )

    final_splits = DatasetDict({
        "train": _tag_domain(indic_prepared["train"], "indic"),
        "validation": _tag_domain(indic_prepared["validation"], "indic"),
        "test": _tag_domain(indic_prepared["test"], "indic"),
    })

    indic_train_sup = int(sum(indic_prepared["train"]["supervised_tokens"]))
    indic_train_tot = int(sum(indic_prepared["train"]["total_tokens"]))
    summary = {
        "model_name": model_name,
        "dataset_source": source,
        "dataset_configs": selection_cfg["configs"],
        "max_length": max_length,
        "enable_thinking": enable_thinking,
        "selected_languages": selection_cfg["languages"],
        "samples_per_language_per_category": selection_cfg[
            "samples_per_language_per_category"
        ],
        "indic_selection_stats": indic_selection_stats,
        "indic_train_samples": len(indic_prepared["train"]),
        "indic_train_total_tokens": indic_train_tot,
        "indic_train_supervised_tokens": indic_train_sup,
        "indic_train_language_category_counts": _count_lang_cat(final_splits["train"]),
        "validation_samples": len(final_splits["validation"]),
        "validation_language_category_counts": _count_lang_cat(final_splits["validation"]),
        "test_samples": len(final_splits["test"]),
        "test_language_category_counts": _count_lang_cat(final_splits["test"]),
        "english_replay_enabled": bool(english_source and english_ratio > 0),
    }

    if english_source and english_ratio > 0:
        # Collect fingerprints from ALL Indic splits so English replay never duplicates Indic data.
        indic_fingerprints = set()
        for split in indic_prepared.values():
            for msgs in split["messages"]:
                indic_fingerprints.add(conversation_fingerprint(msgs))

        en_dataset_dict, en_summary = prepare_english_replay_dataset(
            source=english_source,
            output_dir=english_output_dir,
            tokenizer=tokenizer,
            max_length=max_length,
            sample_count=english_max_samples if english_max_samples > 0 else 10000,
            seed=english_seed,
            sampling_strategy=english_sampling_strategy,
            config_name=english_config,
            split=english_split,
            cache_dir=english_cache_dir,
            batch_size=batch_size,
            enable_thinking=enable_thinking,
            load_all_shards=english_load_all_shards,
            existing_fingerprints=indic_fingerprints,
        )

        en_train_pool = _tag_domain(en_dataset_dict["train"], "english")
        if has_english_quota_override(selection_cfg["samples_per_language_per_category"]):
            en_train_pool, en_cap_stats = filter_and_sample_by_language_and_category(
                en_train_pool,
                languages=None,
                samples_per_lang_cat=selection_cfg["samples_per_language_per_category"],
                language_column="language",
                category_column="category",
                seed=english_seed,
                label="english_replay",
            )
            summary["english_category_selection_stats"] = en_cap_stats

        en_train_selected, en_train_sup = select_english_by_supervised_tokens(
            indic_prepared["train"],
            en_train_pool,
            english_ratio,
        )
        en_train_tot = int(sum(en_train_selected["total_tokens"]))

        final_splits["train"] = concatenate_datasets([
            final_splits["train"],
            _tag_domain(en_train_selected, "english"),
        ]).shuffle(seed=english_seed)

        # Validation and test splits remain strictly IndicAlign-only (isolated).
        if "test" in en_dataset_dict and len(en_dataset_dict["test"]) > 0:
            final_splits["test_english"] = _tag_domain(
                en_dataset_dict["test"], "english"
            )

        total_sup = indic_train_sup + en_train_sup
        actual_token_ratio = en_train_sup / total_sup if total_sup else 0.0
        actual_sample_ratio = (
            len(en_train_selected) / len(final_splits["train"])
            if len(final_splits["train"])
            else 0.0
        )

        summary.update({
            "english_source": english_source,
            "english_output_dir": str(english_output_dir),
            "english_pool_samples": len(en_dataset_dict["train"]),
            "english_selected_train_samples": len(en_train_selected),
            "english_train_total_tokens": en_train_tot,
            "english_train_supervised_tokens": en_train_sup,
            "merged_train_samples": len(final_splits["train"]),
            "merged_train_total_tokens": indic_train_tot + en_train_tot,
            "merged_train_supervised_tokens": total_sup,
            "target_supervised_token_ratio": english_ratio,
            "actual_supervised_token_ratio": actual_token_ratio,
            "actual_sample_ratio": actual_sample_ratio,
            "test_english_samples": len(final_splits.get("test_english", [])),
            "english_preprocessing_summary": en_summary,
        })

        print(
            f"\nMerged replay summary (target supervised-token share={english_ratio:.2%}):\n"
            f"  train samples : {len(indic_prepared['train']):,} indic + {len(en_train_selected):,} english = {len(final_splits['train']):,} ({actual_sample_ratio:.2%} rows)\n"
            f"  train sup toks: {indic_train_sup:,} indic + {en_train_sup:,} english = {total_sup:,} ({actual_token_ratio:.2%} supervised tokens)\n"
            f"  validation    : {len(final_splits['validation']):,} indic-only (isolated)\n"
            f"  test          : {len(final_splits['test']):,} indic-only (isolated)\n"
            f"  test_english  : {len(final_splits.get('test_english', [])):,} english-only",
            flush=True,
        )

    output_path = Path(output_dir)
    if (output_path / "dataset_dict.json").exists():
        for existing_dir in output_path.iterdir():
            if existing_dir.is_dir() and existing_dir.name in {
                "train", "validation", "test", "test_english"
            }:
                shutil.rmtree(existing_dir)
        (output_path / "dataset_dict.json").unlink(missing_ok=True)
    output_path.mkdir(parents=True, exist_ok=True)
    final_splits.save_to_disk(str(output_path))
    (output_path / "dataset_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print("Dataset saved successfully!")
    print("Location:", output_path.resolve())
    for split_name, split in final_splits.items():
        print(split_name, "| Examples:", len(split), "| Columns:", split.column_names)
    return final_splits, summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default=DATASET_SOURCE)
    parser.add_argument("--indic-data-dir", default=INDIC_DATA_DIR)
    parser.add_argument("--output-dir", default=DATA_DIR)
    parser.add_argument("--model-name", default=MODEL_NAME)
    parser.add_argument("--max-length", type=int, default=MAX_LENGTH)
    parser.add_argument("--batch-size", type=int, default=DATASET_MAP_BATCH_SIZE)
    parser.add_argument("--english-source", default=ENGLISH_DATASET_SOURCE)
    parser.add_argument("--english-config", default=ENGLISH_DATASET_CONFIG)
    parser.add_argument("--english-split", default=ENGLISH_DATASET_SPLIT)
    parser.add_argument("--english-ratio", type=float, default=ENGLISH_REPLAY_RATIO)
    parser.add_argument("--english-max-samples", type=int, default=ENGLISH_MAX_SAMPLES)
    parser.add_argument("--english-seed", type=int, default=ENGLISH_SEED)
    parser.add_argument("--english-sampling-strategy", default=ENGLISH_SAMPLING_STRATEGY)
    parser.add_argument("--english-cache-dir", default=ENGLISH_DATASET_CACHE_DIR)
    parser.add_argument("--english-output-dir", default=ENGLISH_OUTPUT_DIR)
    parser.add_argument("--english-load-all-shards", action="store_true", default=ENGLISH_LOAD_ALL_SHARDS)
    parser.add_argument("--dataset-config", default=DATASET_CONFIG_FILE)
    parser.add_argument("--languages", default=None, help="Comma-separated languages (e.g. hi,bn,ta or 'all')")
    parser.add_argument(
        "--samples-per-lang-cat",
        default=None,
        help="Language total (int or '50%%'), or JSON dict mapping language -> count/%%/category map",
    )
    parser.add_argument("--language-column", default=None)
    parser.add_argument("--category-column", default=None)
    parser.add_argument(
        "--dataset-configs",
        default=None,
        help="Comma-separated ai4bharat/indic-align subsets (default: Dolly_T,Indic_ShareLlama,OpenAssistant_T,WikiHow,Wiki_Conv,Wiki_Chat)",
    )
    parser.add_argument(
        "--include-romanized",
        action="store_true",
        default=INDIC_ALIGN_INCLUDE_ROMANIZED,
        help="Include Romanized (*_Latn) columns from ai4bharat/indic-align.",
    )
    parser.add_argument(
        "--stream-buffer",
        type=float,
        default=INDIC_ALIGN_STREAM_BUFFER,
        help="Over-fetch multiplier during ai4bharat/indic-align streaming to cover MAX_LENGTH filtering.",
    )
    parser.add_argument(
        "--indic-max-rows-per-config",
        type=int,
        default=INDIC_ALIGN_MAX_ROWS_PER_CONFIG,
        help="Max Parquet rows to scan per IndicAlign subset when capped (0 = unlimited).",
    )
    args = parser.parse_args()
    prepare_dataset(
        source=args.source,
        indic_data_dir=args.indic_data_dir,
        output_dir=args.output_dir,
        model_name=args.model_name,
        max_length=args.max_length,
        batch_size=args.batch_size,
        english_source=args.english_source,
        english_config=args.english_config,
        english_split=args.english_split,
        english_ratio=args.english_ratio,
        english_max_samples=args.english_max_samples,
        english_seed=args.english_seed,
        english_sampling_strategy=args.english_sampling_strategy,
        english_cache_dir=args.english_cache_dir,
        english_output_dir=args.english_output_dir,
        english_load_all_shards=args.english_load_all_shards,
        dataset_config_file=args.dataset_config,
        languages=args.languages,
        samples_per_lang_cat=args.samples_per_lang_cat,
        language_column=args.language_column,
        category_column=args.category_column,
        dataset_configs=args.dataset_configs,
        include_romanized=args.include_romanized,
        indic_align_stream_buffer=args.stream_buffer,
        indic_align_max_rows_per_config=args.indic_max_rows_per_config,
    )


if __name__ == "__main__":
    main()
