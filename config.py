"""Central configuration. Override values with environment variables."""

import os

# Model and dataset locations are local paths or Hugging Face identifiers/URLs.
MODEL_NAME = os.getenv("QWEN_MODEL_NAME", "Qwen/Qwen3-0.6B")
DATASET_SOURCE = os.getenv(
    "QWEN_DATASET_SOURCE",
    "hf://datasets/adityabanerjee13/indic-sft-mini/indicalign_sft_80k.jsonl",
)
DATA_DIR = os.getenv("QWEN_DATA_DIR", "./data/indic_sft_assistant_only")
OUTPUT_DIR = os.getenv("QWEN_OUTPUT_DIR", "./outputs/qwen3-0.6b-indic")
FINAL_DIR = os.getenv("QWEN_FINAL_DIR", "./outputs/qwen3-0.6b-indic-final")

# Dataset preparation
MAX_LENGTH = int(os.getenv("QWEN_MAX_LENGTH", "3096"))
DATASET_MAP_BATCH_SIZE = int(os.getenv("QWEN_DATASET_MAP_BATCH_SIZE", "32"))
SPLIT_SEED = int(os.getenv("QWEN_SPLIT_SEED", "42"))

# Training configuration (values retained from the distributed notebook)
NUM_EPOCHS = float(os.getenv("QWEN_NUM_EPOCHS", "1"))
PER_DEVICE_BATCH_SIZE = int(os.getenv("QWEN_PER_DEVICE_BATCH_SIZE", "1"))
PER_DEVICE_EVAL_BATCH_SIZE = int(os.getenv("QWEN_PER_DEVICE_EVAL_BATCH_SIZE", "1"))
GRADIENT_ACCUMULATION_STEPS = int(os.getenv("QWEN_GRADIENT_ACCUMULATION_STEPS", "16"))
LEARNING_RATE = float(os.getenv("QWEN_LEARNING_RATE", "1e-5"))
WEIGHT_DECAY = float(os.getenv("QWEN_WEIGHT_DECAY", "0.01"))
WARMUP_STEPS = int(os.getenv("QWEN_WARMUP_STEPS", "96"))
WARMUP_RATIO = float(os.getenv("QWEN_WARMUP_RATIO", "0.06"))
MAX_GRAD_NORM = float(os.getenv("QWEN_MAX_GRAD_NORM", "1.0"))
EVAL_STEPS = int(os.getenv("QWEN_EVAL_STEPS", "500"))
SAVE_STEPS = int(os.getenv("QWEN_SAVE_STEPS", "1000"))
LOGGING_STEPS = int(os.getenv("QWEN_LOGGING_STEPS", "10"))
SAVE_TOTAL_LIMIT = int(os.getenv("QWEN_SAVE_TOTAL_LIMIT", "2"))
PAD_TOKEN_ID = int(os.getenv("QWEN_PAD_TOKEN_ID", "151643"))
LABEL_PAD_TOKEN_ID = -100
PAD_TO_MULTIPLE_OF = int(os.getenv("QWEN_PAD_TO_MULTIPLE_OF", "8"))


if __name__ == "__main__":
    for name in sorted(key for key in globals() if key.isupper()):
        print(f"{name}={globals()[name]}")
