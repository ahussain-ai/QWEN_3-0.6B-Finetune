"""Download, split, assistant-mask, length-filter, validate, and save data."""

import argparse
import shutil
from collections import Counter
from pathlib import Path

from datasets import DatasetDict, load_dataset
from transformers import AutoTokenizer

from config import (
    DATASET_MAP_BATCH_SIZE,
    DATASET_SOURCE,
    DATA_DIR,
    LABEL_PAD_TOKEN_ID,
    MAX_LENGTH,
    MODEL_NAME,
    SPLIT_SEED,
)
from data.assistant_masking import build_assistant_only_labels


def _preprocess_batch(batch, tokenizer):
    input_ids_batch = []
    attention_mask_batch = []
    labels_batch = []
    for messages in batch["messages"]:
        input_ids, attention_mask, labels, _ = build_assistant_only_labels(
            messages, tokenizer
        )
        input_ids_batch.append(input_ids)
        attention_mask_batch.append(attention_mask)
        labels_batch.append(labels)
    return {
        "input_ids": input_ids_batch,
        "attention_mask": attention_mask_batch,
        "labels": labels_batch,
    }


def prepare_dataset(source=DATASET_SOURCE, output_dir=DATA_DIR,
                    model_name=MODEL_NAME, max_length=MAX_LENGTH,
                    batch_size=DATASET_MAP_BATCH_SIZE):
    print("Downloading dataset...")
    dataset = load_dataset("json", data_files={"train": source}, split="train")
    print("Original dataset:", len(dataset))

    # First split: 90% train, 10% temporary
    split_1 = dataset.train_test_split(test_size=0.10, seed=SPLIT_SEED)
    # Second split: divide temporary into validation and test
    split_2 = split_1["test"].train_test_split(test_size=0.50, seed=SPLIT_SEED)

    splits = DatasetDict({
        "train": split_1["train"],
        "validation": split_2["train"],
        "test": split_2["test"],
    })

    print("\nDataset distribution:")
    for split_name, split in splits.items():
        print(split_name.title() + ":", len(split))
        if "language" in split.column_names:
            print("Language distribution:", Counter(split["language"]))

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    print("Tokenizer loaded:", model_name)
    print("Vocabulary size:", len(tokenizer))

    # Batched Dataset.map enables configurable batch processing.
    tokenized = DatasetDict()
    for split_name, split in splits.items():
        tokenized[split_name] = split.map(
            lambda batch: _preprocess_batch(batch, tokenizer),
            batched=True,
            batch_size=batch_size,
            desc=f"Building assistant-only labels: {split_name}",
        )

    filtered = DatasetDict()
    for split_name, split in tokenized.items():
        before = len(split)
        length_filtered = split.filter(
            lambda example: len(example["input_ids"]) <= max_length,
            desc=f"Filtering {split_name} examples by sequence length",
        )
        after_length = len(length_filtered)
        filtered[split_name] = length_filtered.filter(
            lambda example: any(
                label != LABEL_PAD_TOKEN_ID for label in example["labels"]
            ),
            desc=f"Filtering empty assistant responses: {split_name}",
        )
        print(
            f"{split_name}: before={before}, after_length={after_length}, "
            f"after_non_empty={len(filtered[split_name])}"
        )
        if len(filtered[split_name]) == 0:
            raise ValueError(f"No examples remain in {split_name} after filtering.")
        max_remaining = max(len(x) for x in filtered[split_name]["input_ids"])
        print("Maximum remaining length:", max_remaining)

    output_path = Path(output_dir)
    if (output_path / "dataset_dict.json").exists():
        for split_name in filtered.keys():
            split_dir = output_path / split_name
            if split_dir.is_dir():
                shutil.rmtree(split_dir)
        (output_path / "dataset_dict.json").unlink(missing_ok=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    filtered.save_to_disk(str(output_path))
    print("Dataset saved successfully!")
    print("Location:", output_path.resolve())
    for split_name, split in filtered.items():
        print(split_name, "| Examples:", len(split), "| Columns:", split.column_names)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default=DATASET_SOURCE)
    parser.add_argument("--output-dir", default=DATA_DIR)
    parser.add_argument("--model-name", default=MODEL_NAME)
    parser.add_argument("--max-length", type=int, default=MAX_LENGTH)
    parser.add_argument("--batch-size", type=int, default=DATASET_MAP_BATCH_SIZE)
    args = parser.parse_args()
    prepare_dataset(args.source, args.output_dir, args.model_name,
                    args.max_length, args.batch_size)


if __name__ == "__main__":
    main()
