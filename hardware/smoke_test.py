"""One-batch forward/backward smoke test using TRL SFTTrainer and assistant_only_loss."""

import argparse
import gc
import tempfile
import torch
from datasets import load_from_disk
from transformers import AutoModelForCausalLM
from trl import SFTConfig, SFTTrainer

from config import (
    ASSISTANT_ONLY_LOSS,
    DATA_DIR,
    ENABLE_THINKING,
    MAX_LENGTH,
    MODEL_NAME,
    PAD_TO_MULTIPLE_OF,
    PAD_TOKEN_ID,
    PRECISION,
)
from data.validate_dataset import (
    ensure_assistant_chat_template,
    ensure_conversational_dataset,
    load_tokenizer,
)
from training.engine import _resolve_chat_template_kwargs, resolve_precision


def run_smoke_test(model_name=MODEL_NAME, data_dir=DATA_DIR, sample_count=1):
    if not torch.cuda.is_available():
        raise RuntimeError("The smoke test requires a CUDA GPU.")

    gc.collect()
    torch.cuda.empty_cache()
    device = torch.device("cuda:0")
    print("Device:", device)

    tokenizer = load_tokenizer(model_name, expected_pad_token_id=PAD_TOKEN_ID)
    if ASSISTANT_ONLY_LOSS and ensure_assistant_chat_template(tokenizer):
        print("Patched tokenizer chat_template with {% generation %} markers for assistant_only_loss.", flush=True)

    use_fp16, use_bf16, _ = resolve_precision(PRECISION)
    model_dtype = (
        torch.bfloat16
        if use_bf16
        else (torch.float16 if use_fp16 else torch.float32)
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=model_dtype,
        low_cpu_mem_usage=True,
        use_safetensors=True,
    ).to(device)
    model.train()

    dataset = load_from_disk(data_dir)
    train_dataset = dataset["train"] if "train" in dataset else dataset
    subset = ensure_conversational_dataset(
        train_dataset.select(range(sample_count)), "Smoke test", verbose=False
    )

    with tempfile.TemporaryDirectory() as tmp_dir:
        sft_config = SFTConfig(
            output_dir=tmp_dir,
            per_device_train_batch_size=sample_count,
            max_length=MAX_LENGTH,
            packing=False,
            assistant_only_loss=ASSISTANT_ONLY_LOSS,
            pad_to_multiple_of=PAD_TO_MULTIPLE_OF,
            **_resolve_chat_template_kwargs(ENABLE_THINKING),
            eval_strategy="no",
            save_strategy="no",
            logging_strategy="no",
            report_to="none",
            fp16=False,
            bf16=False,
            remove_unused_columns=True,
        )
        trainer = SFTTrainer(
            model=model,
            args=sft_config,
            train_dataset=subset,
            processing_class=tokenizer,
        )
        batch = {
            key: value.to(device)
            for key, value in next(iter(trainer.get_train_dataloader())).items()
            if isinstance(value, torch.Tensor)
        }

    for key, value in batch.items():
        print(key, value.shape, value.dtype)

    if ASSISTANT_ONLY_LOSS:
        labels = batch["labels"]
        masked_count = int((labels == -100).sum().item())
        supervised_count = int((labels != -100).sum().item())
        print(f"Labels: masked={masked_count}, supervised={supervised_count}")
        assert masked_count > 0, "Expected non-assistant tokens to be masked to -100!"
        assert supervised_count > 0, "Expected supervised assistant tokens!"

    model.zero_grad(set_to_none=True)
    with torch.autocast(
        device_type="cuda",
        dtype=model_dtype,
        enabled=(use_fp16 or use_bf16),
    ):
        outputs = model(**batch)
    loss = outputs.loss
    print("Forward loss:", loss.item())
    if outputs.logits is not None:
        print("Logits shape:", outputs.logits.shape)
    else:
        print("Logits shape: omitted (fused loss)")
    assert torch.isfinite(loss), "Forward loss is NaN or Inf!"
    print("Forward pass: PASSED")

    loss.backward()
    total_grad_norm_sq = 0.0
    grad_parameter_count = 0
    parameters_with_grad = 0
    for parameter in model.parameters():
        if parameter.requires_grad:
            grad_parameter_count += 1
            if parameter.grad is not None:
                parameters_with_grad += 1
                grad_norm = parameter.grad.detach().norm(2, dtype=torch.float32).item()
                total_grad_norm_sq += grad_norm ** 2

    total_grad_norm = total_grad_norm_sq ** 0.5
    print("Trainable parameters:", grad_parameter_count)
    print("Parameters with gradients:", parameters_with_grad)
    print("Gradient norm:", total_grad_norm)
    assert parameters_with_grad > 0, "No gradients were generated!"
    assert torch.isfinite(torch.tensor(total_grad_norm)), "Invalid gradient norm!"
    assert total_grad_norm > 0, "Gradient norm is zero!"
    print("Backward pass: PASSED")

    model.zero_grad(set_to_none=True)
    del outputs, loss, batch, subset, trainer, model
    gc.collect()
    torch.cuda.empty_cache()
    print("Validation cleanup completed.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-name", default=MODEL_NAME)
    parser.add_argument("--data-dir", default=DATA_DIR)
    parser.add_argument("--sample-count", type=int, default=1)
    args = parser.parse_args()
    run_smoke_test(args.model_name, args.data_dir, args.sample_count)


if __name__ == "__main__":
    main()
