"""Shared conversational dataset helpers and CLI split validator."""

import argparse
from datasets import load_from_disk
from config import DATA_DIR


def count_non_empty_assistant_turns(messages):
    """Return the count of non-empty assistant turns in a conversation."""
    if not isinstance(messages, list) or not messages:
        return 0
    return sum(
        1
        for msg in messages
        if isinstance(msg, dict)
        and msg.get("role") == "assistant"
        and bool(str(msg.get("content", "")).strip())
    )


def has_non_empty_assistant(messages):
    """Return True if a conversation contains at least one non-empty assistant turn."""
    return count_non_empty_assistant_turns(messages) > 0


def ensure_conversational_dataset(dataset, split_name, verbose=True):
    """Ensure SFTTrainer receives only the conversational 'messages' column."""
    columns = set(dataset.column_names)
    if "messages" not in columns:
        raise ValueError(
            f"{split_name}: Missing 'messages' column required for TRL SFTTrainer. "
            "Re-run `python -m data.prepare_dataset`."
        )
    if columns != {"messages"}:
        if verbose and ({"input_ids", "labels"} & columns):
            print(
                f"Stripping legacy pre-tokenized columns from {split_name} "
                "so SFTTrainer applies the chat template and assistant_only_loss.",
                flush=True,
            )
        return dataset.select_columns(["messages"])
    return dataset


def load_tokenizer(model_name, expected_pad_token_id=None):
    """Load tokenizer, ensure a pad token exists, and optionally verify its ID."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if expected_pad_token_id is not None and tokenizer.pad_token_id != expected_pad_token_id:
        raise ValueError(
            f"Unexpected PAD token ID: {tokenizer.pad_token_id}. "
            f"Expected {expected_pad_token_id}. Set QWEN_PAD_TOKEN_ID if appropriate."
        )
    return tokenizer


def _extract_assistant_spans(rendered, enable_thinking=False):
    """Return character (start, end) spans for assistant content + <|im_end|>."""
    assistant_spans = []
    assistant_marker = "<|im_start|>assistant\n"
    end_marker = "<|im_end|>"
    empty_thinking = "<think>\n\n</think>\n\n"
    search_pos = 0

    while True:
        start = rendered.find(assistant_marker, search_pos)
        if start == -1:
            break
        content_start = start + len(assistant_marker)
        content_end = rendered.find(end_marker, content_start)
        if content_end == -1:
            raise ValueError("Assistant message has no closing <|im_end|> token.")

        if not enable_thinking and rendered.startswith(empty_thinking, content_start):
            content_start += len(empty_thinking)

        span_end = content_end + len(end_marker)
        if span_end > content_start:
            assistant_spans.append((content_start, span_end))
        search_pos = span_end
    return assistant_spans


def build_assistant_only_labels(messages, tokenizer, enable_thinking=False):
    """Render Qwen3 chat template and construct assistant-only labels (-100 masked)."""
    rendered = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=enable_thinking,
    )
    chat_encoded = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=False,
        return_dict=True,
        enable_thinking=enable_thinking,
    )
    input_ids = list(chat_encoded["input_ids"])

    offset_encoded = tokenizer(
        rendered,
        add_special_tokens=False,
        return_offsets_mapping=True,
    )
    if input_ids != list(offset_encoded["input_ids"]):
        raise ValueError(
            "Chat template token IDs do not match offset tokenization. "
            "Cannot safely construct assistant-only labels."
        )

    assistant_spans = _extract_assistant_spans(rendered, enable_thinking=enable_thinking)

    labels = []
    for token_id, (token_start, token_end) in zip(
        input_ids, offset_encoded["offset_mapping"]
    ):
        is_assistant = any(
            token_start < span_end and token_end > span_start
            for span_start, span_end in assistant_spans
        )
        labels.append(token_id if is_assistant else -100)

    return {
        "rendered": rendered,
        "input_ids": input_ids,
        "attention_mask": list(offset_encoded["attention_mask"]),
        "labels": labels,
        "assistant_spans": assistant_spans,
    }


def compute_batch_token_stats(messages_batch, tokenizer, enable_thinking=False, max_length=None):
    """Compute (total_tokens, supervised_tokens, has_assistant) using batched tokenization."""
    n = len(messages_batch)
    total_tokens = [0] * n
    supervised_tokens = [0] * n
    has_assistant = [has_non_empty_assistant(msgs) for msgs in messages_batch]

    valid_indices = [idx for idx, ok in enumerate(has_assistant) if ok]
    if not valid_indices:
        return total_tokens, supervised_tokens, has_assistant

    rendered_list = [
        tokenizer.apply_chat_template(
            messages_batch[idx],
            tokenize=False,
            add_generation_prompt=False,
            enable_thinking=enable_thinking,
        )
        for idx in valid_indices
    ]
    encoded = tokenizer(
        rendered_list,
        add_special_tokens=False,
        return_offsets_mapping=True,
    )

    for pos, orig_idx in enumerate(valid_indices):
        ids = encoded["input_ids"][pos]
        offsets = encoded["offset_mapping"][pos]
        seq_len = len(ids)
        total_tokens[orig_idx] = seq_len
        if max_length is not None and seq_len > max_length:
            continue
        try:
            spans = _extract_assistant_spans(
                rendered_list[pos], enable_thinking=enable_thinking
            )
            supervised_tokens[orig_idx] = sum(
                1
                for tok_start, tok_end in offsets
                if any(tok_start < end and tok_end > start for start, end in spans)
            )
        except ValueError:
            total_tokens[orig_idx] = (max_length + 1) if max_length is not None else 0
            supervised_tokens[orig_idx] = 0

    return total_tokens, supervised_tokens, has_assistant


def compute_token_stats(messages, tokenizer, enable_thinking=False):
    """Return (total_tokens, supervised_assistant_tokens) for a conversation."""
    built = build_assistant_only_labels(
        messages, tokenizer, enable_thinking=enable_thinking
    )
    total_tokens = len(built["input_ids"])
    supervised_tokens = sum(1 for tok_id in built["labels"] if tok_id != -100)
    return total_tokens, supervised_tokens


def validate_dataset(dataset, split_name):
    if "messages" not in set(dataset.column_names):
        raise ValueError(f"{split_name}: Missing required 'messages' column.")
    if len(dataset) == 0:
        raise ValueError(f"{split_name}: Dataset is empty.")

    assistant_turns = 0
    empty_examples = 0
    for messages in dataset["messages"]:
        turns = count_non_empty_assistant_turns(messages)
        assistant_turns += turns
        if turns == 0:
            empty_examples += 1

    print(
        f"{split_name}: {len(dataset):,} examples | "
        f"{assistant_turns:,} non-empty assistant turns | "
        f"{empty_examples:,} invalid/empty-assistant examples",
        flush=True,
    )
    if assistant_turns == 0 or empty_examples > 0:
        raise ValueError(f"{split_name}: Invalid conversational dataset.")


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
