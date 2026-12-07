

import os

# Set before importing torch
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import gc
import torch
from datasets import load_from_disk
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
)

from config import (
    MODEL_NAME, DATA_DIR, OUTPUT_DIR, FINAL_DIR, NUM_EPOCHS,
    PER_DEVICE_BATCH_SIZE, PER_DEVICE_EVAL_BATCH_SIZE,
    GRADIENT_ACCUMULATION_STEPS, LEARNING_RATE, WEIGHT_DECAY,
    WARMUP_STEPS, MAX_GRAD_NORM, EVAL_STEPS, SAVE_STEPS,
    LOGGING_STEPS, SAVE_TOTAL_LIMIT, PAD_TOKEN_ID,
    LABEL_PAD_TOKEN_ID, PAD_TO_MULTIPLE_OF,
)
from data.collator import AssistantOnlyDataCollator


# DATA VALIDATION


def validate_dataset(dataset, split_name):

    required_columns = {
        "input_ids",
        "attention_mask",
        "labels",
    }

    missing_columns = required_columns - set(dataset.column_names)

    if missing_columns:
        raise ValueError(
            f"{split_name}: Missing columns: {missing_columns}"
        )

    if len(dataset) == 0:
        raise ValueError(f"{split_name}: Dataset is empty.")

    supervised_tokens = 0
    empty_examples = 0

    for example in dataset:

        count = sum(
            token != LABEL_PAD_TOKEN_ID
            for token in example["labels"]
        )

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
        raise ValueError(
            f"{split_name}: Invalid supervised labels."
        )



# MAIN


def run_training(distributed=False):

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for model training.")

    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))

    if distributed and world_size < 2:
        raise RuntimeError("FSDP2 training requires at least two processes.")
    if not distributed and world_size != 1:
        raise RuntimeError("Single-GPU training must run with WORLD_SIZE=1.")

    torch.cuda.set_device(local_rank)
    torch.cuda.reset_peak_memory_stats(local_rank)

    print(
        f"\n[Rank {rank}] Starting training process.",
        flush=True,
    )

   
    # TOKENIZER
   

    print(f"[Rank {rank}] Loading tokenizer...", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if tokenizer.pad_token_id != PAD_TOKEN_ID:
        raise ValueError(
            f"Unexpected PAD token ID: {tokenizer.pad_token_id}. "
            f"Expected {PAD_TOKEN_ID}."
        )

   
    # DATASETS
   

    print(f"[Rank {rank}] Loading datasets...", flush=True)

    train_dataset = load_from_disk(
        f"{DATA_DIR}/train"
    )

    validation_dataset = load_from_disk(
        f"{DATA_DIR}/validation"
    )

    test_dataset = load_from_disk(
        f"{DATA_DIR}/test"
    )

    print(
        f"[Rank {rank}] Dataset sizes: "
        f"Train={len(train_dataset):,}, "
        f"Validation={len(validation_dataset):,}, "
        f"Test={len(test_dataset):,}",
        flush=True,
    )

    # Uncomment if you want a full dataset validation pass.
    #
    # validate_dataset(train_dataset, "Train")
    # validate_dataset(validation_dataset, "Validation")
    # validate_dataset(test_dataset, "Test")

   
    # MODEL
   

    print(
        f"[Rank {rank}] Loading Qwen3-0.6B...",
        flush=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        dtype=torch.float32,
        attn_implementation="sdpa",
    )

    model.config.use_cache = False
    model.config.pad_token_id = tokenizer.pad_token_id

    total_params = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print(
        f"[Rank {rank}] Parameters: {total_params:,}",
        flush=True,
    )

   
    # DATA COLLATOR
   

    data_collator = AssistantOnlyDataCollator(
        tokenizer=tokenizer,
        pad_to_multiple_of=PAD_TO_MULTIPLE_OF,
    )

   
    # TRAINING ARGUMENTS
   

    training_args = TrainingArguments(

        output_dir=OUTPUT_DIR,

        # Training duration
        num_train_epochs=NUM_EPOCHS,

        # Batch configuration
        per_device_train_batch_size=PER_DEVICE_BATCH_SIZE,
        per_device_eval_batch_size=PER_DEVICE_EVAL_BATCH_SIZE,

        gradient_accumulation_steps=(
            GRADIENT_ACCUMULATION_STEPS
        ),

        # Optimizer
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        optim="adamw_torch",

        # Scheduler
        lr_scheduler_type="cosine",
        warmup_steps=WARMUP_STEPS,

        # Gradient clipping
        max_grad_norm=MAX_GRAD_NORM,

        # Precision
        fp16=True,
        bf16=False,

        # Validation
        eval_strategy="steps",
        eval_steps=EVAL_STEPS,

        prediction_loss_only=True,
        eval_accumulation_steps=8,

        # CHECKPOINTING
        save_strategy="steps",
        save_steps=SAVE_STEPS,
        save_total_limit=SAVE_TOTAL_LIMIT,
        save_only_model=False,

        # Logging
        logging_strategy="steps",
        logging_steps=LOGGING_STEPS,

        # Runtime
        dataloader_num_workers=2,
        dataloader_pin_memory=True,

        disable_tqdm=False,
        logging_first_step=True,

        # Dataset handling
        remove_unused_columns=False,
        average_tokens_across_devices=True,

        # Reporting
        report_to="none",

        # FSDP2 is enabled only for the multi-GPU path.
        fsdp="full_shard" if distributed else "",

        fsdp_config=(
            {
                "version": 2,
                "reshard_after_forward": True,
                "auto_wrap_policy": "TRANSFORMER_BASED_WRAP",
                "transformer_layer_cls_to_wrap": ["Qwen3DecoderLayer"],
                "activation_checkpointing": True,
                "cpu_offload": False,
                "state_dict_type": "FULL_STATE_DICT",
            }
            if distributed else None
        ),
    )

   
    # TRAINER
   

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        data_collator=data_collator,
        processing_class=tokenizer,
    )

   
    # TRAINING SUMMARY
   

    if trainer.is_world_process_zero():

        print("\n" + "=" * 65)
        print("QWEN3-0.6B ASSISTANT-ONLY FINE-TUNING")
        print("=" * 65)

        print(f"Epochs: {NUM_EPOCHS}")

        print(
            f"Per-GPU batch size: {PER_DEVICE_BATCH_SIZE}"
        )

        print(
            f"Gradient accumulation: "
            f"{GRADIENT_ACCUMULATION_STEPS}"
        )

        print(
            "Effective batch size:",
            PER_DEVICE_BATCH_SIZE
            * GRADIENT_ACCUMULATION_STEPS
            * world_size,
        )

        print(f"Learning rate: {LEARNING_RATE}")
        print(f"Warmup steps: {WARMUP_STEPS}")

        print("Precision: FP16 mixed precision")
        print("Distributed training: FSDP2" if distributed else "Distributed training: disabled (single GPU)")

        print(f"Validation interval: {EVAL_STEPS}")
        print(f"Checkpoint interval: {SAVE_STEPS}")
        print(f"Maximum retained checkpoints: {SAVE_TOTAL_LIMIT}")

        print("Full optimizer/scheduler state: ENABLED")
        print("Final model saving: ENABLED")

        print("=" * 65 + "\n")

   
    # TRAIN
   

    # Fresh assistant-only training stage.
    # Do NOT resume the previous full-sequence optimizer state.

    train_result = trainer.train()

    if trainer.is_world_process_zero():

        print("\n" + "=" * 65)
        print("TRAINING COMPLETED")
        print("=" * 65)

        print(
            "Training metrics:",
            train_result.metrics,
            flush=True,
        )

   
    # FINAL TEST EVALUATION
   

    if trainer.is_world_process_zero():

        print(
            "\nStarting final test evaluation...",
            flush=True,
        )

    test_metrics = trainer.evaluate(
        eval_dataset=test_dataset,
        metric_key_prefix="test",
    )

    if trainer.is_world_process_zero():

        print("\n" + "=" * 65)
        print("FINAL TEST RESULTS")
        print("=" * 65)

        for key, value in test_metrics.items():
            print(f"{key}: {value}")

   
    # SAVE FINAL MODEL
   

    print(
        f"[Rank {rank}] Saving final model...",
        flush=True,
    )

    # All ranks participate in FSDP model-state gathering.
    trainer.save_model(FINAL_DIR)

    if trainer.is_world_process_zero():

        tokenizer.save_pretrained(FINAL_DIR)

        print(
            f"Final model saved to: {FINAL_DIR}",
            flush=True,
        )

   
    # GPU MEMORY
   

    peak_memory = (
        torch.cuda.max_memory_allocated(local_rank)
        / (1024 ** 3)
    )

    print(
        f"[Rank {rank}] Peak GPU allocated memory: "
        f"{peak_memory:.2f} GB",
        flush=True,
    )

    gc.collect()
    torch.cuda.empty_cache()


