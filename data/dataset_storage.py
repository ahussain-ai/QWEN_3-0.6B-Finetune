"""Load and inspect an already-prepared DatasetDict."""

import argparse
from datasets import load_from_disk
from config import DATA_DIR


def load_prepared_dataset(data_dir=DATA_DIR):
    dataset = load_from_disk(data_dir)
    for split_name, split in dataset.items():
        print(split_name.title() + ":", len(split))
    return dataset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=DATA_DIR)
    args = parser.parse_args()
    load_prepared_dataset(args.data_dir)


if __name__ == "__main__":
    main()
