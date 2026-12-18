"""Shared conversational dataset helpers and CLI split validator."""

import argparse
import re
from datasets import load_from_disk
from config import DATA_DIR

_GENERATION_MARKER_RE = re.compile(r"\{%-?\s*generation\s*-?%\}")

# Qwen3 training template matching TRL's qwen3_training.jinja (for older TRL releases
# that do not auto-patch {% generation %} / {% endgeneration %} markers).
_QWEN3_TRAINING_CHAT_TEMPLATE = """{%- if tools %}
    {{- '<|im_start|>system\\n' }}
    {%- if messages[0].role == 'system' %}
        {{- messages[0].content + '\\n\\n' }}
    {%- endif %}
    {{- "# Tools\\n\\nYou may call one or more functions to assist with the user query.\\n\\nYou are provided with function signatures within <tools></tools> XML tags:\\n<tools>" }}
    {%- for tool in tools %}
        {{- "\\n" }}
        {{- tool | tojson }}
    {%- endfor %}
    {{- "\\n</tools>\\n\\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\\n<tool_call>\\n{\\"name\\": <function-name>, \\"arguments\\": <args-json-object>}\\n</tool_call><|im_end|>\\n" }}
{%- else %}
    {%- if messages[0].role == 'system' %}
        {{- '<|im_start|>system\\n' + messages[0].content + '<|im_end|>\\n' }}
    {%- endif %}
{%- endif %}
{%- set ns = namespace(multi_step_tool=true, last_query_index=messages|length - 1) %}
{%- for message in messages[::-1] %}
    {%- set index = (messages|length - 1) - loop.index0 %}
    {%- if ns.multi_step_tool and message.role == "user" and message.content is string and not(message.content.startswith('<tool_response>') and message.content.endswith('</tool_response>')) %}
        {%- set ns.multi_step_tool = false %}
        {%- set ns.last_query_index = index %}
    {%- endif %}
{%- endfor %}
{%- for message in messages %}
    {%- if message.content is string %}
        {%- set content = message.content %}
    {%- else %}
        {%- set content = '' %}
    {%- endif %}
    {%- if (message.role == "user") or (message.role == "system" and not loop.first) %}
        {{- '<|im_start|>' + message.role + '\\n' + content + '<|im_end|>' + '\\n' }}
    {%- elif message.role == "assistant" %}
        {%- set reasoning_content = '' %}
        {%- if message.reasoning_content is string %}
            {%- set reasoning_content = message.reasoning_content %}
        {%- else %}
            {%- if '</think>' in content %}
                {%- set reasoning_content = content.split('</think>')[0].rstrip('\\n').split('<think>')[-1].lstrip('\\n') %}
                {%- set content = content.split('</think>')[-1].lstrip('\\n') %}
            {%- endif %}
        {%- endif %}
        {{- '<|im_start|>' + message.role + '\\n' }}
        {%- generation %}
        {{- '<think>\\n' + reasoning_content.strip('\\n') + '\\n</think>\\n\\n' + content.lstrip('\\n') }}
        {%- if message.tool_calls %}
            {%- for tool_call in message.tool_calls %}
                {%- if (loop.first and content) or (not loop.first) %}
                    {{- '\\n' }}
                {%- endif %}
                {%- if tool_call.function %}
                    {%- set tool_call = tool_call.function %}
                {%- endif %}
                {{- '<tool_call>\\n{"name": "' }}
                {{- tool_call.name }}
                {{- '", "arguments": ' }}
                {%- if tool_call.arguments is string %}
                    {{- tool_call.arguments }}
                {%- else %}
                    {{- tool_call.arguments | tojson }}
                {%- endif %}
                {{- '}\\n</tool_call>' }}
            {%- endfor %}
        {%- endif %}
        {{- '<|im_end|>\\n' }}
        {%- endgeneration %}
    {%- elif message.role == "tool" %}
        {%- if loop.first or (messages[loop.index0 - 1].role != "tool") %}
            {{- '<|im_start|>user' }}
        {%- endif %}
        {{- '\\n<tool_response>\\n' }}
        {{- content }}
        {{- '\\n</tool_response>' }}
        {%- if loop.last or (messages[loop.index0 + 1].role != "tool") %}
            {{- '<|im_end|>\\n' }}
        {%- endif %}
    {%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}
    {{- '<|im_start|>assistant\\n' }}
    {%- if enable_thinking is defined and enable_thinking is false %}
        {{- '<think>\\n\\n</think>\\n\\n' }}
    {%- endif %}
{%- endif %}"""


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


def ensure_assistant_chat_template(tokenizer):
    """Ensure tokenizer.chat_template has {% generation %} markers for TRL assistant_only_loss."""
    raw_tmpl = getattr(tokenizer, "chat_template", None)
    if isinstance(raw_tmpl, dict):
        tmpl = raw_tmpl.get("default") or ""
    else:
        tmpl = raw_tmpl or ""
    if not isinstance(tmpl, str) or not tmpl:
        try:
            tmpl = tokenizer.get_chat_template() or ""
        except Exception:
            tmpl = ""

    if _GENERATION_MARKER_RE.search(tmpl):
        return False

    patched = None
    try:
        from trl.chat_template_utils import get_training_chat_template

        candidate = get_training_chat_template(tokenizer)
        if isinstance(candidate, str) and _GENERATION_MARKER_RE.search(candidate):
            patched = candidate
    except Exception:
        patched = None

    if not patched and "<|im_start|>" in tmpl and "<|im_end|>" in tmpl:
        if "enable_thinking" in tmpl or "<think>" in tmpl:
            patched = _QWEN3_TRAINING_CHAT_TEMPLATE

    if patched:
        tokenizer.chat_template = patched

    after_tmpl = getattr(tokenizer, "chat_template", None)
    if isinstance(after_tmpl, dict):
        after_tmpl = after_tmpl.get("default") or ""
    if not isinstance(after_tmpl, str) or not _GENERATION_MARKER_RE.search(after_tmpl):
        raise ValueError(
            "Tokenizer chat_template lacks {% generation %} markers required by "
            "assistant_only_loss=True and could not be auto-patched "
            f"(type={type(raw_tmpl).__name__}, len={len(tmpl)}, "
            f"has_im_start={'<|im_start|>' in tmpl}, "
            f"has_enable_thinking={'enable_thinking' in tmpl})."
        )

    probe = tokenizer.apply_chat_template(
        [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi"},
        ],
        tokenize=True,
        return_dict=True,
        return_assistant_tokens_mask=True,
    )
    masks = probe.get("assistant_masks") or []
    if not masks or 1 not in masks or 0 not in masks:
        raise ValueError(
            "Patched chat_template did not produce valid assistant_masks for assistant_only_loss=True."
        )
    return True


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
