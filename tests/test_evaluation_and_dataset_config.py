"""Unit tests for configurable language/category selection and model evaluation."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from datasets import Dataset, DatasetDict
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from config import MODEL_NAME, PAD_TOKEN_ID
from data.prepare_dataset import prepare_dataset
from data.selection import (
    allocate_even_waterfill,
    allocate_language_category_quotas,
    filter_and_sample_by_language_and_category,
    load_dataset_selection_config,
    parse_samples_per_lang_cat_spec,
)
from data.validate_dataset import ensure_conversational_dataset, load_tokenizer
from evaluation.compare import compare_models
from evaluation.metrics import (
    aggregate_loss_records,
    compute_char_ngram_f1,
    compute_perplexity,
    compute_rouge_l_f1,
    compute_token_accuracy_counts,
    compute_token_f1,
    strip_thinking_block,
)


class DatasetConfigAndEvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = load_tokenizer(MODEL_NAME, expected_pad_token_id=PAD_TOKEN_ID)

    def test_config_language_and_eval_env_overrides(self):
        # Default excludes 'pa' and 'or'
        default_proc = subprocess.run(
            [sys.executable, "-c", "import config, json; print(json.dumps(config.INDIC_LANGUAGES))"],
            cwd=str(Path(__file__).resolve().parent.parent),
            capture_output=True,
            text=True,
            check=True,
        )
        default_langs = json.loads(default_proc.stdout.strip())
        self.assertEqual(default_langs, ["bn", "gu", "hi", "kn", "ml", "mr", "ta", "te"])
        self.assertNotIn("pa", default_langs)
        self.assertNotIn("or", default_langs)

        code = (
            "import config, json; "
            "print(json.dumps({"
            "'langs': config.INDIC_LANGUAGES, "
            "'spec': config.SAMPLES_PER_LANGUAGE_PER_CATEGORY, "
            "'cmp': config.EVAL_COMPARE_BASE, "
            "'splits': config.EVAL_SPLITS"
            "}))"
        )
        env = dict(os.environ)
        env["QWEN_INDIC_LANGUAGES"] = "all"
        env["QWEN_SAMPLES_PER_LANGUAGE_PER_CATEGORY"] = "25%"
        env["QWEN_EVAL_COMPARE_BASE"] = "true"
        env["QWEN_EVAL_SPLITS"] = "test"
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(Path(__file__).resolve().parent.parent),
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        parsed = json.loads(proc.stdout.strip())
        self.assertIsNone(parsed["langs"])
        self.assertEqual(parsed["spec"], "25%")
        self.assertTrue(parsed["cmp"])
        self.assertEqual(parsed["splits"], ["test"])

    def test_even_waterfill_and_percentage_allocation(self):
        # 10 categories: c0 only has 60 samples (< 100), c1..c9 have 200 each.
        # Budget = 1000 -> c0 takes all 60, remaining 940 split evenly across 9 cats (104/105).
        cat_counts = {"c0": 60}
        for i in range(1, 10):
            cat_counts[f"c{i}"] = 200

        alloc = allocate_even_waterfill(cat_counts, 1000)
        self.assertEqual(alloc["c0"], 60)
        self.assertEqual(sum(alloc.values()), 1000)
        for i in range(1, 10):
            self.assertIn(alloc[f"c{i}"], (104, 105))

        # Budget smaller than available when all categories are ample -> exact equal split
        ample_counts = {f"c{i}": 500 for i in range(10)}
        equal_alloc = allocate_even_waterfill(ample_counts, 1000)
        self.assertEqual(equal_alloc, {f"c{i}": 100 for i in range(10)})

        # Percentage per language (50% of 1000 = 500, evenly split across 2 categories)
        spec_pct = parse_samples_per_lang_cat_spec({"hi": "50%"})
        hi_alloc = allocate_language_category_quotas(
            {"chat": 600, "howto": 400}, spec_pct["hi"]
        )
        self.assertEqual(sum(hi_alloc.values()), 500)
        self.assertEqual(hi_alloc, {"chat": 250, "howto": 250})

        # Weighted percentage split of total budget with shortfall redistribution:
        # total=1000, chat=50% (500), instruction=30% (300), howto=20% (200), but howto only has 100.
        # howto takes all 100; remaining 900 redistributes 5:3 between chat & instruction -> 563 & 337.
        spec_weighted = parse_samples_per_lang_cat_spec({
            "hi": {"total": 1000, "chat": "50%", "instruction": "30%", "howto": "20%"}
        })
        w_alloc = allocate_language_category_quotas(
            {"chat": 800, "instruction": 800, "howto": 100},
            spec_weighted["hi"],
        )
        self.assertEqual(w_alloc["howto"], 100)
        self.assertEqual(sum(w_alloc.values()), 1000)
        self.assertGreater(w_alloc["chat"], 500)
        self.assertGreater(w_alloc["instruction"], 300)

    def test_selection_config_precedence_and_category_caps(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            cfg_path = Path(tmp_dir) / "dataset_config.json"
            cfg_path.write_text(
                json.dumps({
                    "languages": ["hi", "bn"],
                    "samples_per_language_per_category": {
                        "hi": {"dolly": 300, "*": 150},
                        "bn": 200,
                        "en": {"alpaca": 50},
                    },
                }),
                encoding="utf-8",
            )
            cfg = load_dataset_selection_config(dataset_config_file=str(cfg_path))
            self.assertEqual(cfg["languages"], ["hi", "bn"])
            spec = cfg["samples_per_language_per_category"]

            hi_alloc = allocate_language_category_quotas(
                {"dolly": 500, "oasst": 500}, spec["hi"]
            )
            self.assertEqual(hi_alloc, {"dolly": 300, "oasst": 150})

            bn_alloc = allocate_language_category_quotas(
                {"dolly": 500, "oasst": 500}, spec["bn"]
            )
            self.assertEqual(bn_alloc, {"dolly": 100, "oasst": 100})

    def test_filter_and_sample_by_language_and_category(self):
        rows = []
        for lang in ("hi", "bn", "ta"):
            # Uneven category sizes: dolly=8, oasst=2
            for cat, n in (("dolly", 8), ("oasst", 2)):
                for i in range(n):
                    rows.append({
                        "language": lang,
                        "category": cat,
                        "prompt": f"{lang}-{cat}-q-{i}",
                        "response": f"{lang}-{cat}-a-{i}",
                    })
        ds = Dataset.from_list(rows)

        # hi=6 -> even split wants 3+3, but oasst only has 2 -> takes 2 oasst + 4 dolly = 6!
        # bn=50% of 10 = 5 -> 2 oasst + 3 dolly = 5!
        filtered, stats = filter_and_sample_by_language_and_category(
            ds,
            languages=["hi", "bn"],
            samples_per_lang_cat={"hi": 6, "bn": "50%"},
            seed=42,
        )
        self.assertEqual(set(filtered["language"]), {"hi", "bn"})
        self.assertEqual(len(filtered), 11)
        self.assertEqual(stats["after_language_filter"], 20)
        self.assertEqual(stats["after_sampling"], 11)
        self.assertEqual(stats["after_language_category_counts"]["hi::oasst"], 2)
        self.assertEqual(stats["after_language_category_counts"]["hi::dolly"], 4)
        self.assertEqual(stats["after_language_category_counts"]["bn::oasst"], 2)
        self.assertEqual(stats["after_language_category_counts"]["bn::dolly"], 3)

        # Deterministic repeatability
        filtered_2, _ = filter_and_sample_by_language_and_category(
            ds,
            languages=["hi", "bn"],
            samples_per_lang_cat={"hi": 6, "bn": "50%"},
            seed=42,
        )
        self.assertEqual(filtered["prompt"], filtered_2["prompt"])

        # Missing requested language fails clearly
        with self.assertRaises(ValueError):
            filter_and_sample_by_language_and_category(ds, languages=["ml"])

    def test_prepare_dataset_with_json_config_and_metadata_preservation(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            indic_jsonl = tmp / "indic_raw.jsonl"
            en_jsonl = tmp / "en_raw.jsonl"
            cfg_json = tmp / "dataset_config.json"
            en_out_dir = tmp / "english_replay"
            merged_dir = tmp / "merged"

            indic_rows = []
            for lang, q_prefix, a_prefix in (
                ("hi", "भारत के बारे में", "यह एक विस्तृत जानकारी है"),
                ("bn", "বাংলা ভাষা সম্পর্কে", "এটি একটি বিস্তারিত উত্তর"),
                ("pa", "ਪੰਜਾਬੀ ਬਾਰੇ", "ਇਹ ਇੱਕ ਜਵਾਬ ਹੈ"),
            ):
                for cat, n in (("dolly", 30), ("oasst", 10)):
                    for i in range(n):
                        indic_rows.append({
                            "language": lang,
                            "category": cat,
                            "messages": [
                                {"role": "user", "content": f"{q_prefix} ({cat}) #{i}"},
                                {"role": "assistant", "content": f"{a_prefix} ({cat}) #{i}।"},
                            ],
                        })
            with open(indic_jsonl, "w", encoding="utf-8") as fh:
                for row in indic_rows:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")

            en_rows = []
            for i in range(24):
                en_rows.append({
                    "id": f"en_{i}",
                    "source": "sharegpt" if i % 2 == 0 else "alpaca_gpt4",
                    "conversations": [
                        {"from": "human", "value": f"Explain English topic {i} concisely."},
                        {
                            "from": "gpt",
                            "value": f"Topic {i} is an everyday principle used in clear reasoning and communication.",
                        },
                    ],
                })
            with open(en_jsonl, "w", encoding="utf-8") as fh:
                for row in en_rows:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")

            cfg_json.write_text(
                json.dumps({
                    "languages": ["hi", "bn"],
                    "samples_per_language_per_category": {
                        "hi": 30,
                        "bn": "75%",
                        "en": {"alpaca": 6, "sharegpt": 6},
                    },
                }),
                encoding="utf-8",
            )

            merged_splits, summary = prepare_dataset(
                source=str(indic_jsonl),
                indic_data_dir="",
                output_dir=str(merged_dir),
                model_name=MODEL_NAME,
                max_length=512,
                batch_size=16,
                enable_thinking=False,
                english_source=str(en_jsonl),
                english_ratio=0.08,
                english_max_samples=16,
                english_seed=42,
                english_output_dir=str(en_out_dir),
                dataset_config_file=str(cfg_json),
            )

            self.assertEqual(summary["selected_languages"], ["hi", "bn"])
            # hi: 30 total (10 oasst + 20 dolly); bn: 75% of 40 = 30 total (10 oasst + 20 dolly) => 60 total
            total_indic = (
                summary["indic_train_samples"]
                + summary["validation_samples"]
                + summary["test_samples"]
            )
            self.assertEqual(total_indic, 60)
            self.assertEqual(set(merged_splits["validation"]["language"]), {"hi", "bn"})
            self.assertEqual(set(merged_splits["test"]["language"]), {"hi", "bn"})
            self.assertIn("category", merged_splits["test"].column_names)

            # Training wrapper still strips metadata down to 'messages' cleanly
            conv = ensure_conversational_dataset(merged_splits["train"], "Train", verbose=False)
            self.assertEqual(conv.column_names, ["messages"])

    def test_evaluation_metrics(self):
        self.assertAlmostEqual(compute_perplexity(0.0), 1.0, places=6)
        self.assertEqual(strip_thinking_block("<think>\n\n</think>\n\nनमस्ते दुनिया"), "नमस्ते दुनिया")
        self.assertAlmostEqual(compute_rouge_l_f1("यह एक परीक्षण है", "यह एक परीक्षण है"), 1.0, places=6)
        self.assertAlmostEqual(compute_token_f1("capital is paris", "the capital is paris"), 6 / 7, places=6)
        self.assertGreater(compute_char_ngram_f1("नई दिल्ली भारत की राजधानी है", "नई दिल्ली भारत की राजधानी"), 0.8)

        logits = torch.zeros(1, 4, 10)
        logits[0, 0, 3] = 5.0
        logits[0, 1, 4] = 5.0
        labels = torch.tensor([[-100, 3, 5, -100]])
        correct, total = compute_token_accuracy_counts(logits, labels)
        self.assertEqual((correct, total), (1, 2))

        agg = aggregate_loss_records([
            {"nll_sum": 2.0, "supervised_tokens": 2, "correct_tokens": 1},
            {"nll_sum": 4.0, "supervised_tokens": 2, "correct_tokens": 1},
        ])
        self.assertAlmostEqual(agg["loss"], 1.5, places=6)
        self.assertAlmostEqual(agg["token_accuracy"], 0.5, places=6)

    def test_compare_models_end_to_end_tiny_qwen3(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            base_dir = tmp / "base_model"
            trained_dir = tmp / "trained_model"
            data_dir = tmp / "eval_data"
            out_dir = tmp / "eval_out"

            tiny_cfg = Qwen3Config(
                vocab_size=len(self.tokenizer),
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=1,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
            torch.manual_seed(1)
            base_model = Qwen3ForCausalLM(tiny_cfg)
            base_model.save_pretrained(base_dir)
            self.tokenizer.save_pretrained(base_dir)

            torch.manual_seed(2)
            trained_model = Qwen3ForCausalLM(tiny_cfg)
            trained_model.save_pretrained(trained_dir)
            self.tokenizer.save_pretrained(trained_dir)

            indic_test = Dataset.from_list([
                {
                    "language": "hi",
                    "category": "dolly",
                    "domain": "indic",
                    "messages": [
                        {"role": "user", "content": "भारत की राजधानी क्या है?"},
                        {"role": "assistant", "content": "भारत की राजधानी नई दिल्ली है।"},
                    ],
                },
                {
                    "language": "bn",
                    "category": "oasst",
                    "domain": "indic",
                    "messages": [
                        {"role": "user", "content": "সূর্য কোন দিকে ওঠে?"},
                        {"role": "assistant", "content": "সূর্য পূর্ব দিকে ওঠে।"},
                    ],
                },
            ])
            en_test = Dataset.from_list([
                {
                    "language": "en",
                    "category": "alpaca",
                    "domain": "english",
                    "messages": [
                        {"role": "user", "content": "What is the capital of France?"},
                        {"role": "assistant", "content": "Paris."},
                    ],
                },
            ])
            DatasetDict({"test": indic_test, "test_english": en_test}).save_to_disk(
                str(data_dir)
            )

            result = compare_models(
                base_model=str(base_dir),
                trained_model=str(trained_dir),
                data_dir=str(data_dir),
                output_dir=str(out_dir),
                splits=("test", "test_english"),
                generation_samples=2,
                max_new_tokens=6,
                batch_size=1,
                precision="fp32",
                enable_thinking=False,
                max_length=256,
            )

            self.assertTrue((out_dir / "base_results.json").is_file())
            self.assertTrue((out_dir / "trained_results.json").is_file())
            self.assertTrue((out_dir / "comparison_summary.json").is_file())
            self.assertTrue((out_dir / "comparison_report.md").is_file())
            self.assertTrue((out_dir / "side_by_side_samples.jsonl").is_file())

            cmp_summary = result["comparison"]
            self.assertIn("test", cmp_summary["splits"])
            self.assertIn("test_english", cmp_summary["splits"])
            self.assertEqual(
                set(cmp_summary["splits"]["test"]["by_language"].keys()),
                {"bn", "hi"},
            )
            self.assertEqual(
                set(cmp_summary["splits"]["test"]["by_category"].keys()),
                {"dolly", "oasst"},
            )
            self.assertIn("loss", cmp_summary["splits"]["test"]["overall"])
            self.assertIn("perplexity", cmp_summary["splits"]["test"]["overall"])

            # Verify cached base_results.json reuse and trained_only mode
            cached_out = tmp / "cached_out"
            cached_res = compare_models(
                base_model=str(base_dir),
                trained_model=str(trained_dir),
                data_dir=str(data_dir),
                output_dir=str(cached_out),
                splits=("test",),
                base_results_path=str(out_dir / "base_results.json"),
                generation_samples=1,
                max_new_tokens=4,
                precision="fp32",
                max_length=256,
            )
            self.assertIn("test", cached_res["comparison"]["splits"])

            trained_only_out = tmp / "trained_only_out"
            trained_only_res = compare_models(
                trained_model=str(trained_dir),
                data_dir=str(data_dir),
                output_dir=str(trained_only_out),
                splits=("test",),
                trained_only=True,
                generation_samples=0,
                precision="fp32",
                max_length=256,
            )
            self.assertIsNone(trained_only_res["comparison"])
            self.assertTrue((trained_only_out / "trained_results.json").is_file())

    def test_warmup_steps_resolution_and_config(self):
        from trl import SFTConfig
        from training.engine import _resolve_warmup_kwargs

        # config.py exposes integer WARMUP_STEPS (default 100), MAX_STEPS (-1), no WARMUP_RATIO
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "import config, json; print(json.dumps({'has_ratio': hasattr(config, 'WARMUP_RATIO'), 'warmup': config.WARMUP_STEPS, 'is_int': isinstance(config.WARMUP_STEPS, int), 'max_steps': config.MAX_STEPS}))",
            ],
            cwd=str(Path(__file__).resolve().parent.parent),
            capture_output=True,
            text=True,
            check=True,
        )
        cfg_data = json.loads(proc.stdout.strip())
        self.assertFalse(cfg_data["has_ratio"])
        self.assertTrue(cfg_data["is_int"])
        self.assertEqual(cfg_data["warmup"], 100)
        self.assertEqual(cfg_data["max_steps"], -1)

        env = dict(os.environ)
        env["QWEN_WARMUP_STEPS"] = "200"
        env["QWEN_MAX_STEPS"] = "2000"
        proc_override = subprocess.run(
            [sys.executable, "-c", "import config, json; print(json.dumps([config.WARMUP_STEPS, config.MAX_STEPS]))"],
            cwd=str(Path(__file__).resolve().parent.parent),
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        ov_vals = json.loads(proc_override.stdout.strip())
        self.assertEqual(ov_vals, [200, 2000])

        kw_ratio, _ = _resolve_warmup_kwargs(0.06)
        kw_steps, _ = _resolve_warmup_kwargs(100)
        kw_zero, _ = _resolve_warmup_kwargs(0)
        self.assertEqual(kw_steps, {"warmup_steps": 100})
        self.assertEqual(kw_zero, {"warmup_steps": 0})
        if "warmup_ratio" not in SFTConfig.__dataclass_fields__:
            self.assertEqual(kw_ratio, {"warmup_steps": 0.06})
        with self.assertRaises(ValueError):
            _resolve_warmup_kwargs(-1)

        with tempfile.TemporaryDirectory() as tmp_dir:
            SFTConfig(
                output_dir=tmp_dir,
                report_to="none",
                use_cpu=not torch.cuda.is_available(),
                bf16=False,
                fp16=False,
                **kw_ratio,
            )
            SFTConfig(
                output_dir=tmp_dir,
                report_to="none",
                use_cpu=not torch.cuda.is_available(),
                bf16=False,
                fp16=False,
                **kw_steps,
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
