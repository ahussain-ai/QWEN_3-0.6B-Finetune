"""One-batch forward/backward smoke test from the notebooks."""

import argparse
import gc
import torch
from datasets import load_from_disk
from transformers import AutoModelForCausalLM, AutoTokenizer

from config import DATA_DIR, MODEL_NAME, PAD_TOKEN_ID
from data.collator import AssistantOnlyDataCollator


def run_smoke_test(model_name=MODEL_NAME, data_dir=DATA_DIR, sample_count=1):
    if not torch.cuda.is_available():
        raise RuntimeError("The notebook smoke test requires a CUDA GPU.")

    gc.collect()
    torch.cuda.empty_cache()
    device = torch.device("cuda:0")
    print("Device:", device)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.pad_token_id != PAD_TOKEN_ID:
        raise ValueError(
            f"Unexpected PAD token ID: {tokenizer.pad_token_id}. "
            f"Expected {PAD_TOKEN_ID}. Set QWEN_PAD_TOKEN_ID if appropriate."
        )

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
        use_safetensors=True,
    ).to(device)
    model.train()

    dataset = load_from_disk(data_dir)
    train_dataset = dataset["train"] if "train" in dataset else dataset
    features = [train_dataset[i] for i in range(sample_count)]
    data_collator = AssistantOnlyDataCollator(tokenizer)
    batch = {key: value.to(device) for key, value in data_collator(features).items()}

    for key, value in batch.items():
        print(key, value.shape, value.dtype)

    model.zero_grad(set_to_none=True)
    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=True):
        outputs = model(**batch)
    loss = outputs.loss
    print("Forward loss:", loss.item())
    print("Logits shape:", outputs.logits.shape)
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
                grad_norm = parameter.grad.detach().float().norm(2).item()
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
    del outputs, loss, batch, features, model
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
