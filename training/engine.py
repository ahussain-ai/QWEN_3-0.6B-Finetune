

import os

# Set before importing torch
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import gc
import shutil
import torch
from datasets import load_from_disk
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    EarlyStoppingCallback,
    TrainingArguments,
    Trainer,
)
from transformers.trainer_utils import get_last_checkpoint

from config import (
    MODEL_NAME, DATA_DIR, OUTPUT_DIR, FINAL_DIR, NUM_EPOCHS, SEED,
    RESUME_FROM_CHECKPOINT, PER_DEVICE_BATCH_SIZE, PER_DEVICE_EVAL_BATCH_SIZE,
    GRADIENT_ACCUMULATION_STEPS, LEARNING_RATE, WEIGHT_DECAY,
    WARMUP_STEPS, WARMUP_RATIO, PRECISION, VALIDATE_DATASET,
    MAX_GRAD_NORM, EVAL_STEPS, SAVE_STEPS,
    LOGGING_STEPS, SAVE_TOTAL_LIMIT, EARLY_STOPPING_PATIENCE,
    EARLY_STOPPING_THRESHOLD, LOAD_BEST_MODEL_AT_END,
    PAD_TOKEN_ID, PAD_TO_MULTIPLE_OF,
)
from data.collator import AssistantOnlyDataCollator
from data.validate_dataset import validate_dataset


def _resolve_precision(precision):
    """Resolve mixed-precision TrainingArguments flags and a display label."""
    mode = precision.strip().lower()
    if mode == "auto":
        if torch.cuda.is_bf16_supported():
            return False, True, "BF16 mixed precision (auto)"
        return True, False, "FP16 mixed precision (auto)"
    if mode == "bf16":
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError(
                "QWEN_PRECISION=bf16 requested, but BF16 is not supported on this CUDA device."
            )
        return False, True, "BF16 mixed precision"
    if mode == "fp16":
        return True, False, "FP16 mixed precision"
    if mode == "fp32":
        return False, False, "FP32 full precision"
    raise ValueError(
        f"Unsupported QWEN_PRECISION={precision!r}. "
        "Expected one of: auto, bf16, fp16, fp32."
    )


def _resolve_warmup_kwargs(warmup_steps, warmup_ratio):
    """Return TrainingArguments warmup kwargs compatible with Transformers v4 and v5."""
    supports_warmup_ratio = "warmup_ratio" in TrainingArguments.__dataclass_fields__
    value = warmup_steps if warmup_steps is not None else warmup_ratio
    if value < 0:
        raise ValueError(f"Warmup value must be >= 0, got {value}.")
    if value < 1:
        if supports_warmup_ratio:
            return {"warmup_ratio": float(value)}, f"{value:.4g} (ratio)"
        return {"warmup_steps": float(value)}, f"{value:.4g} (ratio)"
    steps = int(value)
    return {"warmup_steps": steps}, f"{steps} steps"


def _resolve_resume_checkpoint(resume_setting, output_dir):
    """Resolve optional checkpoint resume mode ('auto', false/empty, or explicit path)."""
    raw = (resume_setting or "").strip()
    if not raw or raw.lower() in {"false", "none", "0", "no"}:
        return None
    if raw.lower() in {"auto", "true", "1", "yes"}:
        if os.path.isdir(output_dir):
            return get_last_checkpoint(output_dir)
        return None
    if not os.path.isdir(raw):
        raise FileNotFoundError(
            f"QWEN_RESUME_FROM_CHECKPOINT path does not exist: {raw}"
        )
    return raw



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

    if VALIDATE_DATASET and rank == 0:
        validate_dataset(train_dataset, "Train")
        validate_dataset(validation_dataset, "Validation")
        validate_dataset(test_dataset, "Test")

   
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

    if EARLY_STOPPING_PATIENCE < 0:
        raise ValueError(
            f"EARLY_STOPPING_PATIENCE must be >= 0, got {EARLY_STOPPING_PATIENCE}."
        )
    if LOAD_BEST_MODEL_AT_END and SAVE_STEPS % EVAL_STEPS != 0:
        raise ValueError(
            f"SAVE_STEPS ({SAVE_STEPS}) must be a multiple of EVAL_STEPS ({EVAL_STEPS}) "
            "when LOAD_BEST_MODEL_AT_END is enabled."
        )
    if EARLY_STOPPING_PATIENCE > 0 and SAVE_STEPS != EVAL_STEPS and rank == 0:
        print(
            f"[Rank {rank}] Warning: SAVE_STEPS ({SAVE_STEPS}) differs from "
            f"EVAL_STEPS ({EVAL_STEPS}); best checkpoints are only recorded on save steps.",
            flush=True,
        )

    use_fp16, use_bf16, precision_label = _resolve_precision(PRECISION)
    warmup_kwargs, warmup_label = _resolve_warmup_kwargs(
        WARMUP_STEPS, WARMUP_RATIO
    )
    resume_checkpoint = _resolve_resume_checkpoint(
        RESUME_FROM_CHECKPOINT, OUTPUT_DIR
    )

    training_args = TrainingArguments(

        output_dir=OUTPUT_DIR,

        # Training duration & reproducibility
        num_train_epochs=NUM_EPOCHS,
        seed=SEED,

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
        **warmup_kwargs,

        # Gradient clipping
        max_grad_norm=MAX_GRAD_NORM,

        # Precision
        fp16=use_fp16,
        bf16=use_bf16,

        # Validation
        eval_strategy="steps",
        eval_steps=EVAL_STEPS,

        prediction_loss_only=True,
        eval_accumulation_steps=8,

        # CHECKPOINTING & BEST-MODEL TRACKING
        save_strategy="steps",
        save_steps=SAVE_STEPS,
        save_total_limit=SAVE_TOTAL_LIMIT,
        save_only_model=False,
        load_best_model_at_end=LOAD_BEST_MODEL_AT_END,
        metric_for_best_model="eval_loss",
        greater_is_better=False,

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

    callbacks = []
    if EARLY_STOPPING_PATIENCE > 0:
        callbacks.append(
            EarlyStoppingCallback(
                early_stopping_patience=EARLY_STOPPING_PATIENCE,
                early_stopping_threshold=EARLY_STOPPING_THRESHOLD,
            )
        )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        data_collator=data_collator,
        processing_class=tokenizer,
        callbacks=callbacks or None,
    )

   
    # TRAINING SUMMARY
   

    if trainer.is_world_process_zero():

        print("\n" + "=" * 65)
        print("QWEN3-0.6B ASSISTANT-ONLY FINE-TUNING")
        print("=" * 65)

        print(f"Epochs: {NUM_EPOCHS}")
        print(f"Seed: {SEED}")
        print(
            "Resume from checkpoint: "
            f"{resume_checkpoint if resume_checkpoint else 'DISABLED (fresh run)'}"
        )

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
        print(f"Warmup: {warmup_label}")

        print(f"Precision: {precision_label}")
        print(
            "Startup dataset validation: "
            f"{'ENABLED' if VALIDATE_DATASET else 'DISABLED'}"
        )
        print("Distributed training: FSDP2" if distributed else "Distributed training: disabled (single GPU)")

        print(f"Validation interval: {EVAL_STEPS}")
        print(f"Checkpoint interval: {SAVE_STEPS}")
        print(f"Maximum retained checkpoints: {SAVE_TOTAL_LIMIT}")
        if EARLY_STOPPING_PATIENCE > 0:
            print(
                f"Early stopping: ENABLED "
                f"(patience={EARLY_STOPPING_PATIENCE}, "
                f"threshold={EARLY_STOPPING_THRESHOLD})"
            )
        else:
            print("Early stopping: DISABLED")
        print(
            "Load best model at end: "
            f"{'ENABLED' if LOAD_BEST_MODEL_AT_END else 'DISABLED'}"
        )

        print("Full optimizer/scheduler state: ENABLED")
        print("Final model saving: ENABLED")

        print("=" * 65 + "\n")

   
    # TRAIN

    train_result = trainer.train(resume_from_checkpoint=resume_checkpoint)
    trainer.save_metrics("train", train_result.metrics)
    trainer.save_state()

    if trainer.is_world_process_zero():

        print("\n" + "=" * 65)
        print("TRAINING COMPLETED")
        print("=" * 65)

        print(
            "Training metrics:",
            train_result.metrics,
            flush=True,
        )
        if trainer.state.max_steps and trainer.state.global_step < trainer.state.max_steps:
            print(
                f"Stopped early at step {trainer.state.global_step} "
                f"of {trainer.state.max_steps}.",
                flush=True,
            )
        if trainer.state.best_metric is not None:
            print(
                f"Best validation loss: {trainer.state.best_metric:.6f} "
                f"(checkpoint: {trainer.state.best_model_checkpoint})",
                flush=True,
            )

   
    # FINAL TEST EVALUATION
   

    if EARLY_STOPPING_PATIENCE > 0:
        trainer.remove_callback(EarlyStoppingCallback)

    if trainer.is_world_process_zero():

        print(
            "\nStarting final test evaluation...",
            flush=True,
        )

    test_metrics = trainer.evaluate(
        eval_dataset=test_dataset,
        metric_key_prefix="test",
    )
    trainer.save_metrics("test", test_metrics)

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
        if os.path.abspath(OUTPUT_DIR) != os.path.abspath(FINAL_DIR):
            for filename in (
                "train_results.json",
                "test_results.json",
                "all_results.json",
                "trainer_state.json",
            ):
                src = os.path.join(OUTPUT_DIR, filename)
                if os.path.isfile(src):
                    shutil.copy2(src, os.path.join(FINAL_DIR, filename))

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


