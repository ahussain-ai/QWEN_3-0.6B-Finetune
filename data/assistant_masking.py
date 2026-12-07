"""Assistant-only label construction from the original notebook."""


def build_assistant_only_labels(messages, tokenizer):
    # Render the complete conversation exactly as the chat template does
    rendered = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=False,
    )

    # Obtain the exact chat-template token IDs
    chat_encoded = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=False,
        return_dict=True,
        enable_thinking=False,
    )
    input_ids = chat_encoded["input_ids"]

    # Obtain offsets using ordinary tokenization
    offset_encoded = tokenizer(
        rendered,
        add_special_tokens=False,
        return_offsets_mapping=True,
    )

    assert input_ids == offset_encoded["input_ids"], (
        "Token IDs do not match. Cannot safely construct labels."
    )

    # Identify assistant response spans in the rendered conversation
    assistant_spans = []
    assistant_marker = "<|im_start|>assistant\n"
    end_marker = "<|im_end|>"
    search_pos = 0

    while True:
        start = rendered.find(assistant_marker, search_pos)
        if start == -1:
            break

        content_start = start + len(assistant_marker)
        content_end = rendered.find(end_marker, content_start)
        if content_end == -1:
            raise ValueError("Assistant message has no ending token.")

        # Exclude the empty thinking block injected by the template
        empty_thinking = "<think>\n\n</think>\n\n"
        if rendered.startswith(empty_thinking, content_start):
            content_start += len(empty_thinking)

        # Include assistant content and its <|im_end|> token
        span_end = content_end + len(end_marker)
        assistant_spans.append((content_start, span_end))
        search_pos = span_end

    # Create labels: assistant tokens retained, everything else masked
    labels = []
    for token_id, (token_start, token_end) in zip(
        input_ids, offset_encoded["offset_mapping"]
    ):
        is_assistant = any(
            token_start < span_end and token_end > span_start
            for span_start, span_end in assistant_spans
        )
        labels.append(token_id if is_assistant else -100)

    return input_ids, offset_encoded["attention_mask"], labels, assistant_spans


def assistant_only_preprocess(example, tokenizer):
    input_ids, attention_mask, labels, _ = build_assistant_only_labels(
        example["messages"], tokenizer
    )
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }
