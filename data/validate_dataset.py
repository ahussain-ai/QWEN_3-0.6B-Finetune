"""Validate saved tokenized splits and report supervised-token statistics."""

import argparse
from datasets import load_from_disk
from config import DATA_DIR, LABEL_PAD_TOKEN_ID


def validate_dataset(dataset, split_name):
    required_columns = {"input_ids", "attention_mask", "labels"}
    missing_columns = required_columns - set(dataset.column_names)
    if missing_columns:
        raise ValueError(f"{split_name}: Missing columns: {missing_columns}")
    if len(dataset) == 0:
        raise ValueError(f"{split_name}: Dataset is empty.")

    supervised_tokens = 0
    empty_examples = 0
    for example in dataset:
        count = sum(token != LABEL_PAD_TOKEN_ID for token in example["labels"])
        supervised_tokens += count
        if count == 0:
            empty_examples += 1

    print(
        f"{split_name}: {len(dataset):,} examples | "
        f"{supervised_tokens:,} supervised tokens | "
        f"{empty_examples:,} empty-label examples",
        flush=True,
    )
    if supervised_tokens == 0 or empty_examples > 0:
        raise ValueError(f"{split_name}: Invalid supervised labels.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=DATA_DIR)
    args = parser.parse_args()
    dataset = load_from_disk(args.data_dir)
    for split_name, split in dataset.items():
        validate_dataset(split, split_name)
    print("Dataset validation passed.")


if __name__ == "__main__":
    main()
