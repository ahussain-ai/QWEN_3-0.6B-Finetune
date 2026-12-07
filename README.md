# Qwen3-0.6B assistant-only fine-tuning

This is a Kaggle-independent extraction of the two supplied notebooks. The original notebooks are retained unchanged under `notebooks/` as an archive so their markdown, experiments, and commented-out cells are not lost.

## Project layout

```text
qwen3_finetuning/
├── config.py
├── main.py
├── requirements.txt
├── environment/
│   ├── dependencies.py
│   └── environment.py
├── data/
│   ├── assistant_masking.py
│   ├── collator.py
│   ├── dataset_storage.py
│   ├── prepare_dataset.py
│   └── validate_dataset.py
├── hardware/
│   ├── distributed_check.py
│   ├── gpu_info.py
│   └── smoke_test.py
├── training/
│   ├── dispatch.py
│   ├── engine.py
│   ├── train_fsdp2.py
│   └── train_single_gpu.py
└── notebooks/
    ├── qwen3-0-6b-sft-v2.ipynb
    └── qwen3-0-6b-sft-v2v2.ipynb
```

## Setup

Run commands from this project directory:

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -r requirements.txt
python -m environment.dependencies
python -m environment.environment
```

Install a PyTorch build appropriate for the host's CUDA driver/runtime if the default `torch` wheel is not suitable.

## Dataset workflow

Prepare the source dataset, build assistant-only labels in batches, filter to the configured maximum length, and save a `DatasetDict`:

```bash
python -m data.prepare_dataset
python -m data.validate_dataset
python -m data.dataset_storage
```

The default source remains the Hugging Face JSONL dataset referenced in the notebook. Override it and the output location without editing source code:

```bash
# Linux/macOS
export QWEN_DATASET_SOURCE='hf://datasets/adityabanerjee13/indic-sft-mini/indicalign_sft_80k.jsonl'
export QWEN_DATA_DIR='./data/indic_sft_assistant_only'

# Windows PowerShell
$env:QWEN_DATASET_SOURCE='hf://datasets/adityabanerjee13/indic-sft-mini/indicalign_sft_80k.jsonl'
$env:QWEN_DATA_DIR='.\data\indic_sft_assistant_only'
```

The saved directory contains `train/`, `validation/`, and `test/` splits.

## Hardware checks

```bash
python -m hardware.gpu_info
python -m hardware.distributed_check
python -m hardware.smoke_test --model-name Qwen/Qwen3-0.6B --data-dir ./data/indic_sft_assistant_only
```

The smoke test runs one batch through a forward and backward pass and checks finite loss and gradients. The source notebooks did not contain a separate GPU stress-test implementation, so none has been invented here.

## Training

Set model/data/output locations and any hyperparameter overrides through environment variables listed in `config.py`. Then run:

```bash
python main.py
```

`main.py` detects visible CUDA devices:

- one GPU: launches `training.train_single_gpu`;
- two or more GPUs: launches `torchrun` with `training.train_fsdp2` and FSDP2.

The paths can also be launched explicitly:

```bash
python -m training.train_single_gpu
python -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=2 -m training.train_fsdp2
```

Do not launch `train_fsdp2` directly with ordinary `python`; it needs a `torchrun`/distributed environment. The dispatcher is the recommended entry point.

## Central configuration

`config.py` is the single source of defaults. Supported environment variables include:

- Paths/model: `QWEN_MODEL_NAME`, `QWEN_DATASET_SOURCE`, `QWEN_DATA_DIR`, `QWEN_OUTPUT_DIR`, `QWEN_FINAL_DIR`
- Data: `QWEN_MAX_LENGTH`, `QWEN_DATASET_MAP_BATCH_SIZE`, `QWEN_SPLIT_SEED`
- Training: `QWEN_NUM_EPOCHS`, `QWEN_SEED`, `QWEN_RESUME_FROM_CHECKPOINT` (`auto` or checkpoint path), `QWEN_PER_DEVICE_BATCH_SIZE`, `QWEN_PER_DEVICE_EVAL_BATCH_SIZE`, `QWEN_GRADIENT_ACCUMULATION_STEPS`, `QWEN_LEARNING_RATE`, `QWEN_WEIGHT_DECAY`, `QWEN_WARMUP_RATIO` (used by default), `QWEN_WARMUP_STEPS` (overrides ratio if set), `QWEN_PRECISION` (`auto`, `bf16`, `fp16`, or `fp32`), `QWEN_VALIDATE_DATASET`, `QWEN_MAX_GRAD_NORM`, `QWEN_EVAL_STEPS`, `QWEN_SAVE_STEPS` (defaults to `QWEN_EVAL_STEPS`), `QWEN_LOGGING_STEPS`, `QWEN_SAVE_TOTAL_LIMIT`
- Early stopping: `QWEN_EARLY_STOPPING_PATIENCE` (`0` disables early stopping), `QWEN_EARLY_STOPPING_THRESHOLD`, `QWEN_LOAD_BEST_MODEL_AT_END`
- Padding: `QWEN_PAD_TOKEN_ID`, `QWEN_PAD_TO_MULTIPLE_OF`

## Notes

- The scripts do not read `/kaggle/input`, write to `/kaggle/working`, invoke `kagglehub`, or require Kaggle notebook magics.
- The original checkpoint-copy/upload experiments and all commented-out notebook cells remain in the archived `.ipynb` files.
- The single-GPU trainer is the same Trainer-based training configuration without FSDP2. The distributed path retains the notebook's FSDP2 wrapping and activation-checkpointing configuration.
- No stress-test implementation was present in the source notebooks.
