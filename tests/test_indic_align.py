"""Unit tests for ai4bharat/indic-align low-disk Parquet streaming loader."""

from pathlib import Path
import tempfile
import unittest

import pyarrow as pa
import pyarrow.parquet as pq

from config import MODEL_NAME, PAD_TOKEN_ID
from data.indic_align import (
    interactions_to_messages,
    is_indic_align_source,
    load_indic_align_dataset,
    normalize_indic_align_configs,
    resolve_wide_language_columns,
)
from data.selection import (
    filter_and_sample_by_language_and_category,
    load_dataset_selection_config,
)
from data.validate_dataset import load_tokenizer


class IndicAlignLoaderTests(unittest.TestCase):
    def test_source_detection_and_config_normalization(self):
        self.assertTrue(is_indic_align_source("ai4bharat/indic-align"))
        self.assertTrue(is_indic_align_source("hf://datasets/ai4bharat/indic-align/"))
        self.assertFalse(is_indic_align_source("adityabanerjee13/indic-sft-mini"))

        cfgs = normalize_indic_align_configs("dolly_t, wiki_chat, Dolly_T")
        self.assertEqual(cfgs, ["Dolly_T", "Wiki_Chat"])
        with self.assertRaises(ValueError):
            normalize_indic_align_configs("NonExistentConfig")

    def test_interactions_to_messages_variants(self):
        # 2D pairs (Dolly_T / Wiki_Chat / ...)
        msgs_2d = interactions_to_messages([
            ["प्रश्न 1", "उत्तर 1"],
            ["प्रश्न 2", "उत्तर 2"],
        ])
        self.assertEqual(len(msgs_2d), 4)
        self.assertEqual([m["role"] for m in msgs_2d], ["user", "assistant", "user", "assistant"])

        # 1D flat interactions (IndoWordNet)
        msgs_1d = interactions_to_messages(["प्रश्न", "उत्तर"])
        self.assertEqual(len(msgs_1d), 2)
        self.assertEqual(msgs_1d[1]["content"], "उत्तर")

        # Invalid/empty cases
        self.assertIsNone(interactions_to_messages(None))
        self.assertIsNone(interactions_to_messages([["प्रश्न", "   "]]))
        self.assertIsNone(interactions_to_messages(["dangling"]))

    def test_flores_column_resolution(self):
        cols = ["doc_id", "eng_Latn", "hin_Deva", "hin_Latn", "ben_Beng", "ory_Orya", "pan_Guru"]
        native_only = resolve_wide_language_columns(cols, languages=["hi", "bn"], include_romanized=False)
        self.assertEqual(native_only, {"hin_Deva": "hi", "ben_Beng": "bn"})

        with_rom = resolve_wide_language_columns(cols, languages=["hi"], include_romanized=True)
        self.assertEqual(with_rom, {"hin_Deva": "hi", "hin_Latn": "hi"})

    def test_streaming_parquet_loader_early_stops_and_filters(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)

            # 1) Wide parallel Dolly_T parquet
            dolly_path = tmp / "dolly.parquet"
            dolly_tbl = pa.table({
                "doc_id": ["d0", "d1", "d2", "d3"],
                "hin_Deva": [
                    [[f"हिंदी प्रश्न {i}", f"हिंदी उत्तर {i}"]] for i in range(4)
                ],
                "ben_Beng": [
                    [[f"বাংলা প্রশ্ন {i}", f"বাংলা উত্তর {i}"]] for i in range(4)
                ],
                "ory_Orya": [
                    [[f"ଓଡ଼ିଆ {i}", f"ଉତ୍ତର {i}"]] for i in range(4)
                ],
            })
            pq.write_table(dolly_tbl, str(dolly_path))

            # 2) Multi-shard Wiki_Chat (shard 1 should NEVER be needed when cap is small)
            wiki_0 = tmp / "wiki_0.parquet"
            wiki_1 = tmp / "wiki_1.parquet"
            pq.write_table(
                pa.table({
                    "doc_id": [f"w0_{i}" for i in range(6)],
                    "hin_Deva": [[[f"विकि {i}", f"उत्तर {i}"]] for i in range(6)],
                    "ben_Beng": [[[f"উইকি {i}", f"উত্তর {i}"]] for i in range(6)],
                }),
                str(wiki_0),
            )
            pq.write_table(
                pa.table({
                    "doc_id": ["bad_row"],
                    "hin_Deva": [[["should not reach", "bad"]]],
                    "ben_Beng": [[["should not reach", "bad"]]],
                }),
                str(wiki_1),
            )

            # 3) Row-oriented IndoWordNet
            iwn_path = tmp / "iwn.parquet"
            pq.write_table(
                pa.table({
                    "id": ["i0", "i1", "i2", "i3"],
                    "language": ["hi", "pa", "bn", "hi"],
                    "interactions": [
                        ["शब्द 1", "अर्थ 1"],
                        ["ਪੰਜਾਬੀ", "ਅਰਥ"],
                        ["শব্দ ২", "অর্থ ২"],
                        ["शब्द 3", "अर्थ 3"],
                    ],
                }),
                str(iwn_path),
            )

            ds = load_indic_align_dataset(
                configs=["Dolly_T", "Wiki_Chat", "IndoWordNet"],
                languages=["hi", "bn"],
                samples_per_lang_cat={"hi": {"Dolly_T": 2, "Wiki_Chat": 2, "IndoWordNet": 1}, "bn": 4},
                buffer_multiplier=1.0,
                batch_size=2,
                shard_map_override={
                    "Dolly_T": [str(dolly_path)],
                    "Wiki_Chat": [str(wiki_0), str(wiki_1)],
                    "IndoWordNet": [str(iwn_path)],
                },
            )

            self.assertEqual(set(ds.column_names), {"messages", "language", "category"})
            # 'pa' and 'ory_Orya' must be excluded; wiki_1 ('should not reach') must not be read for hi/bn
            self.assertEqual(set(ds["language"]), {"hi", "bn"})
            all_text = " ".join(m["content"] for msgs in ds["messages"] for m in msgs)
            self.assertNotIn("should not reach", all_text)

            # Feeds seamlessly into filter_and_sample_by_language_and_category
            sampled, stats = filter_and_sample_by_language_and_category(
                ds,
                languages=["hi", "bn"],
                samples_per_lang_cat={"hi": {"Dolly_T": 2, "Wiki_Chat": 2, "IndoWordNet": 1}, "bn": 4},
                seed=42,
            )
            self.assertEqual(stats["after_language_filter"], len(ds))
            self.assertGreaterEqual(len(sampled), 7)

            # Top-level scalar spec returned by load_dataset_selection_config must be idempotent
            cfg_file = tmp / "scalar_cfg.json"
            cfg_file.write_text('{"languages": ["hi", "bn"], "samples_per_language_per_category": 2}', encoding="utf-8")
            sel_cfg = load_dataset_selection_config(dataset_config_file=str(cfg_file))
            ds_scalar = load_indic_align_dataset(
                configs=["Dolly_T"],
                languages=sel_cfg["languages"],
                samples_per_lang_cat=sel_cfg["samples_per_language_per_category"],
                buffer_multiplier=1.0,
                shard_map_override={"Dolly_T": [str(dolly_path)]},
            )
            sampled_scalar, _ = filter_and_sample_by_language_and_category(
                ds_scalar,
                languages=sel_cfg["languages"],
                samples_per_lang_cat=sel_cfg["samples_per_language_per_category"],
                seed=42,
            )
            self.assertEqual(len(sampled_scalar), 4)

    def test_length_aware_streaming_keeps_valid_quota(self):
        tokenizer = load_tokenizer(MODEL_NAME, expected_pad_token_id=PAD_TOKEN_ID)
        with tempfile.TemporaryDirectory() as tmp_dir:
            p = Path(tmp_dir) / "dolly_len.parquet"
            # First row is blatantly overlong (hits coarse char budget), second is moderately over 48 tokens,
            # next 2 rows are short <= 48 tokens.
            tbl = pa.table({
                "doc_id": ["giant0", "long1", "short0", "short1"],
                "hin_Deva": [
                    [["प्रश्न " * 500, "उत्तर " * 500]],
                    [["प्रश्न " * 30, "उत्तर " * 30]],
                    [["प्रश्न 1", "उत्तर 1"]],
                    [["प्रश्न 2", "उत्तर 2"]],
                ],
            })
            pq.write_table(tbl, str(p))

            ds = load_indic_align_dataset(
                configs=["Dolly_T"],
                languages=["hi"],
                samples_per_lang_cat=2,
                buffer_multiplier=1.0,
                tokenizer=tokenizer,
                max_length=48,
                shard_map_override={"Dolly_T": [str(p)]},
            )
            self.assertEqual(len(ds), 2)
            self.assertEqual(ds["messages"][0][0]["content"], "प्रश्न 1")

    def test_row_group_column_dropping_and_max_rows_cap(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            p = tmp / "wiki_chat_0.parquet"
            rg1 = pa.table({
                "doc_id": [f"r1_{i}" for i in range(4)],
                "hin_Deva": [[[f"hi {i+4}", f"ans {i+4}"]] for i in range(4)],
                "ben_Beng": [[[f"bn {i}", f"uttor {i}"]] for i in range(4)],
            })
            rg0 = pa.table({
                "doc_id": [f"r0_{i}" for i in range(4)],
                "hin_Deva": [[[f"hi {i}", f"ans {i}"]] for i in range(4)],
                "ben_Beng": [None, None, None, None],
            }, schema=rg1.schema)
            rg2 = pa.table({
                "doc_id": [f"r2_{i}" for i in range(4)],
                "hin_Deva": [[[f"hi {i+8}", f"ans {i+8}"]] for i in range(4)],
                "ben_Beng": [[[f"bn {i+4}", f"uttor {i+4}"]] for i in range(4)],
            })
            with pq.ParquetWriter(str(p), rg0.schema) as writer:
                writer.write_table(rg0)
                writer.write_table(rg1)
                writer.write_table(rg2)

            # Without max_rows cap: hi reaches cap (2) in rg0, bn continues into rg1 (and finishes before rg2).
            ds_full = load_indic_align_dataset(
                configs=["Wiki_Chat"],
                languages=["hi", "bn"],
                samples_per_lang_cat=2,
                buffer_multiplier=1.0,
                batch_size=2,
                shard_map_override={"Wiki_Chat": [str(p)]},
            )
            self.assertEqual(ds_full["language"].count("hi"), 2)
            self.assertEqual(ds_full["language"].count("bn"), 2)

            # With max_rows_per_config=4: stops after scanning rg0 (4 rows), even though bn has 0 rows yet.
            ds_capped = load_indic_align_dataset(
                configs=["Wiki_Chat"],
                languages=["hi", "bn"],
                samples_per_lang_cat=4,
                buffer_multiplier=1.0,
                batch_size=2,
                max_rows_per_config=4,
                shard_map_override={"Wiki_Chat": [str(p)]},
            )
            self.assertEqual(ds_capped["language"].count("hi"), 4)
            self.assertEqual(ds_capped["language"].count("bn"), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
