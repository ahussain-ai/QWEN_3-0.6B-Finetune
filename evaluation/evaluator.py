"""Model evaluation runner supporting assistant-only loss, perplexity, and generation."""

from collections import defaultdict
import gc
import os
import random

from datasets import load_from_disk
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModelForCausalLM

from config import (
    ASSISTANT_ONLY_LOSS,
    DATA_DIR,
    ENABLE_THINKING,
    EVAL_MAX_NEW_TOKENS,
    EVAL_TEMPERATURE,
    EVAL_TOP_P,
    MAX_LENGTH,
    PAD_TO_MULTIPLE_OF,
    PAD_TOKEN_ID,
    PER_DEVICE_EVAL_BATCH_SIZE,
    PRECISION,
    SPLIT_SEED,
)
from data.validate_dataset import (
    build_assistant_only_labels,
    load_tokenizer,
    validate_dataset,
)
from evaluation.metrics import (
    aggregate_generation_records,
    aggregate_grouped_metrics,
    aggregate_loss_records,
    compute_generation_pair_metrics,
    compute_token_accuracy_counts,
    strip_thinking_block,
)
from training.engine import resolve_precision


def resolve_eval_device_and_dtype(precision=PRECISION):
    """Resolve evaluation device and model dtype with CPU fallback."""
    if torch.cuda.is_available():
        device = torch.device("cuda:0")
        use_fp16, use_bf16, label = resolve_precision(precision)
        dtype = (
            torch.bfloat16
            if use_bf16
            else (torch.float16 if use_fp16 else torch.float32)
        )
        return device, dtype, f"{label} on cuda:0"
    return torch.device("cpu"), torch.float32, "FP32 on CPU"


def release_model(model):
    """Delete model and clear CUDA memory between sequential model evaluations."""
    if model is not None:
        del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _extract_prompt_and_reference(messages):
    """Split a conversation into prompt messages (up to final assistant) and reference text."""
    last_asst_idx = None
    for idx in range(len(messages) - 1, -1, -1):
        if messages[idx].get("role") == "assistant" and str(messages[idx].get("content", "")).strip():
            last_asst_idx = idx
            break
    if last_asst_idx is None or last_asst_idx == 0:
        return None, None
    return messages[:last_asst_idx], str(messages[last_asst_idx]["content"]).strip()


def select_stratified_indices(rows, max_count, seed=SPLIT_SEED):
    """Deterministically select up to max_count indices stratified by (language, category)."""
    total = len(rows)
    if max_count <= 0 or max_count >= total:
        return list(range(total))

    rng = random.Random(seed)
    buckets = defaultdict(list)
    for idx, row in enumerate(rows):
        buckets[(row.get("language", "unknown"), row.get("category", "default"))].append(idx)

    for bucket in buckets.values():
        rng.shuffle(bucket)

    selected = []
    keys = sorted(buckets.keys())
    cursors = {k: 0 for k in keys}
    while len(selected) < max_count:
        progressed = False
        for key in keys:
            pos = cursors[key]
            if pos < len(buckets[key]):
                selected.append(buckets[key][pos])
                cursors[key] = pos + 1
                progressed = True
                if len(selected) >= max_count:
                    break
        if not progressed:
            break
    return sorted(selected)


def prepare_eval_examples(
    split_dataset,
    tokenizer,
    max_length=MAX_LENGTH,
    enable_thinking=ENABLE_THINKING,
    assistant_only_loss=ASSISTANT_ONLY_LOSS,
    max_samples=0,
    seed=SPLIT_SEED,
):
    """Tokenize split rows with assistant-only masking and extract generation prompts."""
    has_lang = "language" in split_dataset.column_names
    has_cat = "category" in split_dataset.column_names

    raw_rows = []
    for idx in range(len(split_dataset)):
        raw_rows.append({
            "orig_idx": idx,
            "messages": split_dataset[idx]["messages"],
            "language": str(split_dataset[idx]["language"]) if has_lang else "unknown",
            "category": str(split_dataset[idx]["category"]) if has_cat else "default",
        })

    if max_samples > 0 and max_samples < len(raw_rows):
        chosen = select_stratified_indices(raw_rows, max_samples, seed=seed)
        raw_rows = [raw_rows[i] for i in chosen]

    prepared = []
    skipped = 0
    for row in raw_rows:
        messages = row["messages"]
        try:
            if assistant_only_loss:
                built = build_assistant_only_labels(
                    messages, tokenizer, enable_thinking=enable_thinking
                )
                input_ids = built["input_ids"][:max_length]
                attention_mask = built["attention_mask"][:max_length]
                labels = built["labels"][:max_length]
            else:
                encoded = tokenizer.apply_chat_template(
                    messages,
                    tokenize=True,
                    add_generation_prompt=False,
                    return_dict=True,
                    enable_thinking=enable_thinking,
                )
                input_ids = list(encoded["input_ids"])[:max_length]
                attention_mask = list(encoded.get("attention_mask", [1] * len(input_ids)))[:max_length]
                labels = list(input_ids)
        except ValueError:
            skipped += 1
            continue

        # Need at least 2 tokens and at least 1 shifted supervised label.
        if len(input_ids) < 2 or sum(1 for tok in labels[1:] if tok != -100) == 0:
            skipped += 1
            continue

        prompt_messages, reference_text = _extract_prompt_and_reference(messages)
        prepared.append({
            "orig_idx": row["orig_idx"],
            "language": row["language"],
            "category": row["category"],
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "prompt_messages": prompt_messages,
            "reference": reference_text,
        })

    if not prepared:
        raise ValueError("No valid evaluation examples remained after tokenization.")
    return prepared, skipped


def _collate_eval_batch(batch_rows, pad_token_id, pad_to_multiple_of=8):
    max_len = max(len(r["input_ids"]) for r in batch_rows)
    if pad_to_multiple_of and pad_to_multiple_of > 1:
        max_len = ((max_len + pad_to_multiple_of - 1) // pad_to_multiple_of) * pad_to_multiple_of

    input_ids, attention_mask, labels = [], [], []
    for row in batch_rows:
        pad_len = max_len - len(row["input_ids"])
        input_ids.append(row["input_ids"] + [pad_token_id] * pad_len)
        attention_mask.append(row["attention_mask"] + [0] * pad_len)
        labels.append(row["labels"] + [-100] * pad_len)

    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
    }


def evaluate_loss_and_accuracy(
    model,
    prepared_rows,
    pad_token_id,
    batch_size=PER_DEVICE_EVAL_BATCH_SIZE,
    pad_to_multiple_of=PAD_TO_MULTIPLE_OF,
    device=None,
    desc="Evaluating loss",
):
    """Compute exact token-weighted assistant-only cross-entropy loss and token accuracy."""
    if device is None:
        device = next(model.parameters()).device

    model.eval()
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False

    loss_records = []
    with torch.no_grad():
        for start in tqdm(
            range(0, len(prepared_rows), max(1, batch_size)),
            desc=desc,
            leave=False,
        ):
            batch_rows = prepared_rows[start : start + max(1, batch_size)]
            batch = _collate_eval_batch(
                batch_rows,
                pad_token_id=pad_token_id,
                pad_to_multiple_of=pad_to_multiple_of,
            )
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits

            shift_logits = logits[:, :-1, :].float()
            shift_labels = labels[:, 1:]
            vocab_size = shift_logits.size(-1)
            token_losses = F.cross_entropy(
                shift_logits.reshape(-1, vocab_size),
                shift_labels.reshape(-1),
                ignore_index=-100,
                reduction="none",
            ).view(shift_labels.shape)

            mask = shift_labels != -100
            preds = shift_logits.argmax(dim=-1)
            correct_mask = (preds == shift_labels) & mask

            for b_idx, row in enumerate(batch_rows):
                sup_tokens = int(mask[b_idx].sum().item())
                nll_sum = float(token_losses[b_idx].sum().item())
                correct_tokens = int(correct_mask[b_idx].sum().item())
                loss_records.append({
                    "orig_idx": row["orig_idx"],
                    "language": row["language"],
                    "category": row["category"],
                    "nll_sum": nll_sum,
                    "supervised_tokens": sup_tokens,
                    "correct_tokens": correct_tokens,
                    "loss": (nll_sum / sup_tokens) if sup_tokens > 0 else None,
                })

    return aggregate_loss_records(loss_records), loss_records


def evaluate_generations(
    model,
    prepared_rows,
    tokenizer,
    generation_samples=50,
    max_new_tokens=EVAL_MAX_NEW_TOKENS,
    max_prompt_length=MAX_LENGTH,
    temperature=EVAL_TEMPERATURE,
    top_p=EVAL_TOP_P,
    enable_thinking=ENABLE_THINKING,
    batch_size=PER_DEVICE_EVAL_BATCH_SIZE,
    seed=SPLIT_SEED,
    device=None,
    desc="Generating responses",
):
    """Generate responses on a deterministic stratified subset and compute metrics."""
    if generation_samples <= 0:
        return {"num_generations": 0}, []

    gen_candidates = [
        row for row in prepared_rows
        if row["prompt_messages"] is not None and row["reference"] is not None
    ]
    if not gen_candidates:
        return {"num_generations": 0}, []

    selected_idx = select_stratified_indices(gen_candidates, generation_samples, seed=seed)
    subset = [gen_candidates[i] for i in selected_idx]

    if device is None:
        device = next(model.parameters()).device

    model.eval()
    prev_use_cache = getattr(model.config, "use_cache", None)
    if prev_use_cache is not None:
        model.config.use_cache = True

    orig_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"

    records = []
    try:
        gen_kwargs = {
            "max_new_tokens": max_new_tokens,
            "pad_token_id": tokenizer.pad_token_id,
            "eos_token_id": getattr(model.generation_config, "eos_token_id", None)
            or tokenizer.eos_token_id,
            "do_sample": temperature > 0.0,
        }
        if temperature > 0.0:
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = top_p
        else:
            gen_kwargs["temperature"] = None
            gen_kwargs["top_p"] = None
            gen_kwargs["top_k"] = None

        with torch.no_grad():
            for start in tqdm(
                range(0, len(subset), max(1, batch_size)),
                desc=desc,
                leave=False,
            ):
                batch_rows = subset[start : start + max(1, batch_size)]
                rendered_prompts = [
                    tokenizer.apply_chat_template(
                        row["prompt_messages"],
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=enable_thinking,
                    )
                    for row in batch_rows
                ]
                inputs = tokenizer(
                    rendered_prompts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=max_prompt_length,
                    add_special_tokens=False,
                ).to(device)
                prompt_padded_len = inputs["input_ids"].shape[1]

                output_ids = model.generate(**inputs, **gen_kwargs)
                for b_idx, row in enumerate(batch_rows):
                    new_tokens = output_ids[b_idx, prompt_padded_len:]
                    raw_pred = tokenizer.decode(new_tokens, skip_special_tokens=True)
                    prediction = (
                        raw_pred.strip()
                        if enable_thinking
                        else strip_thinking_block(raw_pred)
                    )
                    pair_metrics = compute_generation_pair_metrics(
                        prediction, row["reference"]
                    )
                    user_prompt_text = "\n\n".join(
                        f"[{m['role']}] {m['content']}" for m in row["prompt_messages"]
                    )
                    records.append({
                        "orig_idx": row["orig_idx"],
                        "language": row["language"],
                        "category": row["category"],
                        "prompt_messages": row["prompt_messages"],
                        "prompt_text": user_prompt_text,
                        "reference": row["reference"],
                        "prediction": prediction,
                        "metrics": pair_metrics,
                    })
    finally:
        tokenizer.padding_side = orig_padding_side
        if prev_use_cache is not None:
            model.config.use_cache = prev_use_cache

    return aggregate_generation_records(records), records


def evaluate_model_on_splits(
    model_path,
    model_label="model",
    data_dir=DATA_DIR,
    splits=("test", "test_english"),
    max_length=MAX_LENGTH,
    enable_thinking=ENABLE_THINKING,
    assistant_only_loss=ASSISTANT_ONLY_LOSS,
    max_samples_per_split=0,
    generation_samples=50,
    max_new_tokens=EVAL_MAX_NEW_TOKENS,
    temperature=EVAL_TEMPERATURE,
    top_p=EVAL_TOP_P,
    batch_size=PER_DEVICE_EVAL_BATCH_SIZE,
    precision=PRECISION,
    pad_token_id=PAD_TOKEN_ID,
    pad_to_multiple_of=PAD_TO_MULTIPLE_OF,
    seed=SPLIT_SEED,
    validate_splits=True,
):
    """Evaluate a single model sequentially across splits and release its memory."""
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"Evaluation dataset directory not found: {data_dir}")

    dataset_dict = load_from_disk(data_dir)
    active_splits = [s for s in splits if s in dataset_dict]
    if not active_splits:
        raise ValueError(
            f"None of requested splits {list(splits)} found in '{data_dir}'. "
            f"Available splits: {list(dataset_dict.keys())}"
        )

    device, dtype, runtime_label = resolve_eval_device_and_dtype(precision)
    print(
        f"\n[eval:{model_label}] Loading '{model_path}' ({runtime_label})...",
        flush=True,
    )

    try:
        tokenizer = load_tokenizer(model_path, expected_pad_token_id=pad_token_id)
    except ValueError:
        tokenizer = load_tokenizer(model_path, expected_pad_token_id=None)

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=dtype,
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,
    ).to(device)
    model.config.pad_token_id = tokenizer.pad_token_id
    model.eval()

    split_results = {}
    generation_records_by_split = {}

    try:
        for split_name in active_splits:
            split_ds = dataset_dict[split_name]
            if validate_splits:
                validate_dataset(split_ds, f"{model_label}/{split_name}")

            prepared_rows, skipped = prepare_eval_examples(
                split_ds,
                tokenizer,
                max_length=max_length,
                enable_thinking=enable_thinking,
                assistant_only_loss=assistant_only_loss,
                max_samples=max_samples_per_split,
                seed=seed,
            )

            loss_summary, loss_records = evaluate_loss_and_accuracy(
                model,
                prepared_rows,
                pad_token_id=tokenizer.pad_token_id,
                batch_size=batch_size,
                pad_to_multiple_of=pad_to_multiple_of,
                device=device,
                desc=f"[{model_label}] {split_name} loss",
            )
            gen_summary, gen_records = evaluate_generations(
                model,
                prepared_rows,
                tokenizer,
                generation_samples=generation_samples,
                max_new_tokens=max_new_tokens,
                max_prompt_length=max_length,
                temperature=temperature,
                top_p=top_p,
                enable_thinking=enable_thinking,
                batch_size=batch_size,
                seed=seed,
                device=device,
                desc=f"[{model_label}] {split_name} gen",
            )

            overall = {**loss_summary, **gen_summary, "skipped_examples": skipped}
            by_language = aggregate_grouped_metrics(
                loss_records, gen_records, lambda r: r["language"]
            )
            by_category = aggregate_grouped_metrics(
                loss_records, gen_records, lambda r: r["category"]
            )
            by_language_category = aggregate_grouped_metrics(
                loss_records, gen_records, lambda r: f"{r['language']}::{r['category']}"
            )

            split_results[split_name] = {
                "overall": overall,
                "by_language": by_language,
                "by_category": by_category,
                "by_language_category": by_language_category,
            }
            generation_records_by_split[split_name] = gen_records

            ppl_str = (
                f"{overall['perplexity']:.3f}"
                if overall["perplexity"] is not None
                else "n/a"
            )
            loss_str = (
                f"{overall['loss']:.4f}" if overall["loss"] is not None else "n/a"
            )
            acc_str = (
                f"{overall['token_accuracy']:.2%}"
                if overall["token_accuracy"] is not None
                else "n/a"
            )
            print(
                f"[eval:{model_label}] {split_name}: n={overall['num_examples']:,} | "
                f"loss={loss_str} | ppl={ppl_str} | tok_acc={acc_str}"
                + (
                    f" | rougeL={overall['rouge_l_f1']:.4f} | chrF4={overall['char_4gram_f1']:.4f}"
                    if "rouge_l_f1" in overall
                    else ""
                ),
                flush=True,
            )
    finally:
        release_model(model)

    return {
        "model_label": model_label,
        "model_path": model_path,
        "runtime": runtime_label,
        "data_dir": data_dir,
        "max_length": max_length,
        "enable_thinking": enable_thinking,
        "assistant_only_loss": assistant_only_loss,
        "splits": split_results,
        "generations": generation_records_by_split,
    }
