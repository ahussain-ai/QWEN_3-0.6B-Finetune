"""Assistant-only dynamic padding collator."""

import torch
from config import LABEL_PAD_TOKEN_ID, PAD_TO_MULTIPLE_OF


class AssistantOnlyDataCollator:
    def __init__(self, tokenizer, pad_to_multiple_of=PAD_TO_MULTIPLE_OF):
        self.tokenizer = tokenizer
        self.pad_token_id = tokenizer.pad_token_id
        self.pad_to_multiple_of = pad_to_multiple_of

        if self.pad_token_id is None:
            raise ValueError("Tokenizer must have a pad_token_id.")

    def __call__(self, features):
        max_length = max(len(x["input_ids"]) for x in features)

        if self.pad_to_multiple_of:
            multiple = self.pad_to_multiple_of
            max_length = ((max_length + multiple - 1) // multiple) * multiple

        batch_input_ids = []
        batch_attention_mask = []
        batch_labels = []

        for feature in features:
            input_ids = feature["input_ids"]
            attention_mask = feature["attention_mask"]
            labels = feature["labels"]
            padding_length = max_length - len(input_ids)

            batch_input_ids.append(
                input_ids + [self.pad_token_id] * padding_length
            )
            batch_attention_mask.append(
                attention_mask + [0] * padding_length
            )
            batch_labels.append(
                labels + [LABEL_PAD_TOKEN_ID] * padding_length
            )

        return {
            "input_ids": torch.tensor(batch_input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(batch_attention_mask, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
        }


def main():
    from transformers import AutoTokenizer
    from config import MODEL_NAME

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    collator = AssistantOnlyDataCollator(tokenizer)
    print("Collator initialized.")
    print("PAD token ID:", collator.pad_token_id)


if __name__ == "__main__":
    main()
