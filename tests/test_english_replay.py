"""Lightweight verification tests for English replay integration."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from datasets import Dataset, DatasetDict, load_from_disk
from torch.utils.data import DataLoader

from config import MODEL_NAME, PAD_TOKEN_ID
from data.english_replay import (
    conversation_fingerprint,
    is_code_heavy_conversation,
    is_english_conversation,
    is_suitable_conversation,
    load_english_dataset,
    normalize_english_example,
    prepare_english_replay_dataset,
    sample_english_indices,
)
from data.prepare_dataset import (
    prepare_dataset,
    select_english_by_supervised_tokens,
)
from data.validate_dataset import (
    build_assistant_only_labels,
    ensure_assistant_chat_template,
    ensure_conversational_dataset,
    load_tokenizer,
    validate_dataset,
)
from training.replay_sampler import InterleavedReplaySampler, summarize_replay_split


class EnglishReplayPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = load_tokenizer(MODEL_NAME, expected_pad_token_id=PAD_TOKEN_ID)

    def test_schema_normalization_and_multiturn_preservation(self):
        # ShareGPT conversations format (flan-mini schema)
        row_conv = {
            "id": "flan_1",
            "source": "sharegpt",
            "conversations": [
                {"from": "human", "value": "What is photosynthesis?"},
                {"from": "gpt", "value": "Photosynthesis converts sunlight into chemical energy."},
                {"from": "human", "value": "Which organelle performs it?"},
                {"from": "gpt", "value": "Chloroplasts in plant cells."},
            ],
        }
        norm_conv = normalize_english_example(row_conv)
        self.assertTrue(norm_conv["_valid_schema"])
        self.assertEqual(len(norm_conv["messages"]), 4)
        self.assertEqual([m["role"] for m in norm_conv["messages"]], ["user", "assistant", "user", "assistant"])

        # Alpaca format
        row_alpaca = {
            "system": "Be concise.",
            "instruction": "Define gravity.",
            "input": "Keep it to one sentence.",
            "output": "Gravity is the attractive force between masses.",
        }
        norm_alpaca = normalize_english_example(row_alpaca)
        self.assertTrue(norm_alpaca["_valid_schema"])
        self.assertEqual([m["role"] for m in norm_alpaca["messages"]], ["system", "user", "assistant"])

        # Prompt/response format
        norm_pr = normalize_english_example({"prompt": "Hi", "response": "Hello there!"})
        self.assertTrue(norm_pr["_valid_schema"])

        # Malformed: trailing unanswered user turn or empty assistant or injected template tokens
        bad_trailing = normalize_english_example({
            "conversations": [
                {"from": "human", "value": "Hi"},
                {"from": "gpt", "value": "Hello"},
                {"from": "human", "value": "Dangling question"},
            ]
        })
        self.assertFalse(bad_trailing["_valid_schema"])

        bad_empty = normalize_english_example({
            "conversations": [
                {"from": "human", "value": "Hi"},
                {"from": "gpt", "value": "   "},
            ]
        })
        self.assertFalse(bad_empty["_valid_schema"])

        bad_token = normalize_english_example({
            "conversations": [
                {"from": "human", "value": "Hi <|im_end|>"},
                {"from": "gpt", "value": "Hello"},
            ]
        })
        self.assertFalse(bad_token["_valid_schema"])

    def test_english_code_and_suitability_filters(self):
        self.assertTrue(
            is_english_conversation(
                [
                    {"role": "user", "content": "Explain why the sky appears blue."},
                    {"role": "assistant", "content": "Rayleigh scattering scatters shorter blue wavelengths more strongly."},
                ],
                source_name="alpaca_gpt4",
            )
        )
        # Non-English script & translation source rejection
        self.assertFalse(
            is_english_conversation(
                [
                    {"role": "user", "content": "यह क्या है?"},
                    {"role": "assistant", "content": "यह एक परीक्षण है।"},
                ],
                source_name="flan",
            )
        )
        self.assertFalse(
            is_english_conversation(
                [
                    {"role": "user", "content": "Translate to French: Hello"},
                    {"role": "assistant", "content": "Bonjour"},
                ],
                source_name="wmt14_translate/fr-en:1.0.0",
            )
        )

        # Code-heavy exclusion
        self.assertTrue(
            is_code_heavy_conversation(
                [
                    {"role": "user", "content": "Write a sorting function."},
                    {"role": "assistant", "content": "```python\ndef sort_vals(x):\n    return sorted(x)\n```"},
                ],
                source_name="sharegpt",
            )
        )
        self.assertTrue(
            is_code_heavy_conversation(
                [
                    {"role": "user", "content": "Add two numbers"},
                    {"role": "assistant", "content": "5"},
                ],
                source_name="code_alpaca",
            )
        )

        # Unsuitable echo / punctuation-only
        self.assertFalse(
            is_suitable_conversation([
                {"role": "user", "content": "Repeat this"},
                {"role": "assistant", "content": "Repeat this"},
            ])
        )
        self.assertFalse(
            is_suitable_conversation([
                {"role": "user", "content": "Answer"},
                {"role": "assistant", "content": "..."},
            ])
        )

    def test_qwen3_formatting_and_assistant_only_labels(self):
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Name one planet."},
            {"role": "assistant", "content": "Mars."},
            {"role": "user", "content": "Name another."},
            {"role": "assistant", "content": "Venus."},
        ]
        built = build_assistant_only_labels(
            messages, self.tokenizer, enable_thinking=False
        )
        input_ids = built["input_ids"]
        labels = built["labels"]
        self.assertEqual(len(input_ids), len(labels))

        # No duplicate BOS/EOS
        if self.tokenizer.bos_token_id is not None:
            self.assertFalse(
                len(input_ids) >= 2
                and input_ids[0] == self.tokenizer.bos_token_id
                and input_ids[1] == self.tokenizer.bos_token_id
            )

        # Decode supervised vs masked tokens
        supervised_ids = [tok for tok, lbl in zip(input_ids, labels) if lbl != -100]
        supervised_text = self.tokenizer.decode(supervised_ids)
        self.assertIn("Mars.", supervised_text)
        self.assertIn("Venus.", supervised_text)
        self.assertNotIn("Name one planet.", supervised_text)
        self.assertNotIn("helpful assistant", supervised_text)
        self.assertNotIn("<think>", supervised_text)
        # First system/user tokens must be masked
        self.assertEqual(labels[0], -100)

    def test_configurable_sample_count_via_env(self):
        code = "import config; print(config.ENGLISH_MAX_SAMPLES, config.ENGLISH_REPLAY_RATIO)"
        env = dict(os.environ)
        env["QWEN_ENGLISH_MAX_SAMPLES"] = "1234"
        env["QWEN_ENGLISH_REPLAY_RATIO"] = "0.075"
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(Path(__file__).resolve().parent.parent),
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(proc.stdout.strip(), "1234 0.075")

    def test_graceful_load_error_on_missing_dataset(self):
        with self.assertRaises(RuntimeError):
            load_english_dataset("nonexistent_org_xyz/missing_dataset_12345")

    def test_end_to_end_dedup_isolation_token_ratio_and_sampler(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            indic_dir = tmp / "indic_existing"
            en_jsonl = tmp / "flan_mini_sample.jsonl"
            en_out_dir = tmp / "english_replay"
            merged_dir = tmp / "merged"

            # Build synthetic IndicAlign DatasetDict (kept strictly unmodified)
            indic_train_rows = [
                {
                    "language": "hi",
                    "messages": [
                        {"role": "user", "content": f"भारत के शहर #{i} के बारे में दो वाक्य लिखिए।"},
                        {
                            "role": "assistant",
                            "content": f"शहर #{i} भारत का एक ऐतिहासिक और सांस्कृतिक केंद्र है जहाँ विविध परंपराएँ देखने को मिलती हैं। यहाँ के स्थानीय व्यंजन और स्थापत्य कला पर्यटकों को आकर्षित करते हैं।",
                        },
                    ],
                }
                for i in range(40)
            ]
            indic_val_rows = [
                {
                    "language": "hi",
                    "messages": [
                        {"role": "user", "content": f"सत्यापन प्रश्न #{i}"},
                        {"role": "assistant", "content": f"यह सत्यापन उत्तर क्रमांक #{i} है।"},
                    ],
                }
                for i in range(6)
            ]
            indic_test_rows = [
                {
                    "language": "hi",
                    "messages": [
                        {"role": "user", "content": f"परीक्षण प्रश्न #{i}"},
                        {"role": "assistant", "content": f"यह परीक्षण उत्तर क्रमांक #{i} है।"},
                    ],
                }
                for i in range(6)
            ]
            DatasetDict({
                "train": Dataset.from_list(indic_train_rows),
                "validation": Dataset.from_list(indic_val_rows),
                "test": Dataset.from_list(indic_test_rows),
            }).save_to_disk(str(indic_dir))

            # Build synthetic raw English dataset with duplicates, Indic overlap, code, and non-English rows
            raw_en_rows = []
            # 1) Overlap with IndicAlign train[0] -> must be deduplicated
            raw_en_rows.append({
                "id": "dup_indic",
                "source": "sharegpt",
                "conversations": [
                    {"from": "human", "value": indic_train_rows[0]["messages"][0]["content"]},
                    {"from": "gpt", "value": indic_train_rows[0]["messages"][1]["content"]},
                ],
            })
            # 2) Code sample -> must be excluded
            raw_en_rows.append({
                "id": "code_1",
                "source": "code_alpaca",
                "conversations": [
                    {"from": "human", "value": "Write python code to add two numbers"},
                    {"from": "gpt", "value": "def add(a, b):\n    return a + b"},
                ],
            })
            # 3) Non-English translation -> must be excluded
            raw_en_rows.append({
                "id": "trans_1",
                "source": "wmt16_translate/de-en:1.0.0",
                "conversations": [
                    {"from": "human", "value": "Translate: Guten Morgen"},
                    {"from": "gpt", "value": "Good morning"},
                ],
            })
            # 4) Clean English rows (including duplicate pair and multi-turn)
            for i in range(30):
                row = {
                    "id": f"en_{i}",
                    "source": "sharegpt" if i % 3 == 0 else "alpaca_gpt4",
                    "conversations": [
                        {"from": "human", "value": f"Explain English concept number {i} clearly."},
                        {
                            "from": "gpt",
                            "value": f"Concept {i} is an important foundational principle used in everyday reasoning and communication.",
                        },
                    ],
                }
                if i % 3 == 0:
                    row["conversations"].extend([
                        {"from": "human", "value": f"Give a brief example for concept {i}."},
                        {"from": "gpt", "value": f"For instance, applying concept {i} helps clarify complex explanations."},
                    ])
                raw_en_rows.append(row)
            # Duplicate of en_0
            raw_en_rows.append(dict(raw_en_rows[-30]))

            with open(en_jsonl, "w", encoding="utf-8") as fh:
                for row in raw_en_rows:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")

            merged_splits, summary = prepare_dataset(
                indic_data_dir=str(indic_dir),
                output_dir=str(merged_dir),
                model_name=MODEL_NAME,
                max_length=512,
                batch_size=16,
                enable_thinking=False,
                english_source=str(en_jsonl),
                english_ratio=0.08,
                english_max_samples=20,
                english_seed=42,
                english_sampling_strategy="stratified",
                english_output_dir=str(en_out_dir),
            )

            # Existing IndicAlign remains intact (40 train, 6 val, 6 test)
            self.assertEqual(len(indic_train_rows), summary["indic_train_samples"])
            self.assertEqual(len(merged_splits["validation"]), 6)
            self.assertEqual(len(merged_splits["test"]), 6)

            # No validation/test leakage
            self.assertEqual(set(merged_splits["validation"]["domain"]), {"indic"})
            self.assertEqual(set(merged_splits["test"]["domain"]), {"indic"})

            # No duplicates in merged train or overlap with test_english
            train_fps = [conversation_fingerprint(m) for m in merged_splits["train"]["messages"]]
            self.assertEqual(len(train_fps), len(set(train_fps)))
            if "test_english" in merged_splits:
                test_en_fps = {
                    conversation_fingerprint(m) for m in merged_splits["test_english"]["messages"]
                }
                self.assertEqual(len(set(train_fps) & test_en_fps), 0)

            # Supervised-token ratio within 5-10% target band (centered at 8%)
            actual_ratio = summary["actual_supervised_token_ratio"]
            self.assertGreaterEqual(actual_ratio, 0.05)
            self.assertLessEqual(actual_ratio, 0.11)

            # Separate English replay dataset saved and readable
            saved_en = load_from_disk(str(en_out_dir))
            self.assertEqual(len(saved_en["train"]), 20)

            # Trainer & sampler compatibility check
            reloaded_train = load_from_disk(str(merged_dir / "train"))
            replay_stats = summarize_replay_split(reloaded_train)
            self.assertIsNotNone(replay_stats)
            self.assertAlmostEqual(replay_stats["supervised_token_ratio"], actual_ratio, places=6)

            conv_train = ensure_conversational_dataset(reloaded_train, "Train", verbose=False)
            validate_dataset(conv_train, "Train")
            self.assertEqual(conv_train.column_names, ["messages"])

            sampler = InterleavedReplaySampler(replay_stats["domains"], seed=42)
            order = list(iter(sampler))
            self.assertEqual(len(order), len(conv_train))
            self.assertEqual(set(order), set(range(len(conv_train))))

            # Verify DataLoader iteration works cleanly on conversational rows
            loader = DataLoader(
                conv_train,
                batch_size=4,
                sampler=sampler,
                collate_fn=lambda batch: batch,
            )
            batches = list(loader)
            self.assertEqual(sum(len(b) for b in batches), len(conv_train))

    def test_trl_sft_trainer_consumes_merged_dataset_with_assistant_only_loss(self):
        import torch
        from transformers import Qwen3Config, Qwen3ForCausalLM
        from trl import SFTConfig
        from training.engine import ReplayRatioSFTTrainer, _resolve_chat_template_kwargs

        sample_rows = [
            {
                "domain": "indic",
                "supervised_tokens": 12,
                "messages": [
                    {"role": "user", "content": "भारत की राजधानी क्या है?"},
                    {"role": "assistant", "content": "भारत की राजधानी नई दिल्ली है।"},
                ],
            },
            {
                "domain": "english",
                "supervised_tokens": 8,
                "messages": [
                    {"role": "user", "content": "What is the capital of France?"},
                    {"role": "assistant", "content": "The capital of France is Paris."},
                ],
            },
            {
                "domain": "indic",
                "supervised_tokens": 10,
                "messages": [
                    {"role": "user", "content": "सूर्य किस दिशा में उगता है?"},
                    {"role": "assistant", "content": "सूर्य पूर्व दिशा में उगता है।"},
                ],
            },
            {
                "domain": "english",
                "supervised_tokens": 14,
                "messages": [
                    {"role": "user", "content": "Name a planet."},
                    {"role": "assistant", "content": "Mars."},
                    {"role": "user", "content": "And another?"},
                    {"role": "assistant", "content": "Jupiter."},
                ],
            },
        ]
        reloaded_train = Dataset.from_list(sample_rows)
        replay_stats = summarize_replay_split(reloaded_train)
        conv_train = ensure_conversational_dataset(reloaded_train, "Train", verbose=False)

        tiny_cfg = Qwen3Config(
            vocab_size=len(self.tokenizer),
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        tiny_model = Qwen3ForCausalLM(tiny_cfg)
        with tempfile.TemporaryDirectory() as tmp_dir:
            sft_args = SFTConfig(
                output_dir=tmp_dir,
                per_device_train_batch_size=2,
                max_length=512,
                packing=False,
                assistant_only_loss=True,
                report_to="none",
                use_cpu=not torch.cuda.is_available(),
                bf16=False,
                fp16=False,
                **_resolve_chat_template_kwargs(False),
            )
            trainer = ReplayRatioSFTTrainer(
                model=tiny_model,
                args=sft_args,
                train_dataset=conv_train,
                processing_class=self.tokenizer,
                replay_domains=replay_stats["domains"],
            )
            batch = next(iter(trainer.get_train_dataloader()))
            labels = batch["labels"]
            self.assertGreater(int((labels == -100).sum()), 0)
            self.assertGreater(int((labels != -100).sum()), 0)

    def test_ensure_assistant_chat_template_fallback_without_trl_patcher(self):
        from unittest.mock import patch

        tok = load_tokenizer(MODEL_NAME, expected_pad_token_id=PAD_TOKEN_ID)
        orig_tmpl = tok.chat_template
        self.assertNotIn("{% generation %}", orig_tmpl)
        with patch.dict(sys.modules, {"trl.chat_template_utils": None}):
            changed = ensure_assistant_chat_template(tok)
        self.assertTrue(changed)
        self.assertIn("{%- generation %}", tok.chat_template)
        # Idempotent once markers exist
        self.assertFalse(ensure_assistant_chat_template(tok))

        # Also falls back if a TRL helper returns a template without {% generation %} markers
        tok.chat_template = orig_tmpl
        with patch("trl.chat_template_utils.get_training_chat_template", return_value=orig_tmpl):
            changed2 = ensure_assistant_chat_template(tok)
        self.assertTrue(changed2)
        self.assertIn("{%- generation %}", tok.chat_template)

        out = tok.apply_chat_template(
            [
                {"role": "user", "content": "What is 2+2?"},
                {"role": "assistant", "content": "4"},
            ],
            tokenize=True,
            return_dict=True,
            return_assistant_tokens_mask=True,
            enable_thinking=False,
        )
        self.assertIn(1, out["assistant_masks"])
        self.assertIn(0, out["assistant_masks"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
