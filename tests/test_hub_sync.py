"""Unit tests for data.hub_sync HF dataset push/pull helpers."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from datasets import Dataset, DatasetDict, load_from_disk

from data.hub_sync import pull_prepared_dataset_from_hub, push_prepared_dataset_to_hub
from data.validate_dataset import ensure_conversational_dataset, validate_dataset


def _sample_prepared_dict():
    def _make_split(lang, domain, cat, n):
        return Dataset.from_dict({
            "messages": [
                [
                    {"role": "user", "content": f"Prompt {i} ({lang})"},
                    {"role": "assistant", "content": f"Answer {i} ({lang})"},
                ]
                for i in range(n)
            ],
            "domain": [domain] * n,
            "language": [lang] * n,
            "category": [cat] * n,
            "total_tokens": [24] * n,
            "supervised_tokens": [12] * n,
        })

    return DatasetDict({
        "train": _make_split("hi", "indic", "Dolly_T", 4),
        "validation": _make_split("hi", "indic", "Dolly_T", 2),
        "test": _make_split("hi", "indic", "Dolly_T", 2),
        "test_english": _make_split("en", "english", "alpaca", 2),
    })


class HubSyncTests(unittest.TestCase):
    def test_push_prepared_dataset_validates_and_uploads_summary(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            data_dir = Path(tmp_dir) / "prepared"
            ds = _sample_prepared_dict()
            ds.save_to_disk(str(data_dir))
            (data_dir / "dataset_summary.json").write_text(
                json.dumps({"merged_train_samples": 4}), encoding="utf-8"
            )

            mock_api = MagicMock()
            with (
                patch.object(DatasetDict, "push_to_hub") as mock_push,
                patch("data.hub_sync.HfApi", return_value=mock_api),
            ):
                push_prepared_dataset_to_hub(
                    repo_id="someone/indic-qwen3",
                    data_dir=data_dir,
                    private=True,
                    token="hf_test_token",
                )

            mock_push.assert_called_once()
            kwargs = mock_push.call_args.kwargs
            self.assertEqual(kwargs["repo_id"], "someone/indic-qwen3")
            self.assertTrue(kwargs["private"])
            self.assertEqual(kwargs["token"], "hf_test_token")
            mock_api.upload_file.assert_called_once()
            self.assertEqual(
                mock_api.upload_file.call_args.kwargs["path_in_repo"],
                "dataset_summary.json",
            )

    def test_pull_prepared_dataset_saves_disk_format_and_preserves_metadata(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            out_dir = tmp / "pulled_data"
            fake_remote_summary = tmp / "remote_summary.json"
            fake_remote_summary.write_text('{"target_supervised_token_ratio": 0.25}', encoding="utf-8")

            sample_ds = _sample_prepared_dict()
            with (
                patch("data.hub_sync.load_dataset", return_value=sample_ds) as mock_load,
                patch("data.hub_sync.hf_hub_download", return_value=str(fake_remote_summary)),
            ):
                pull_prepared_dataset_from_hub(
                    repo_id="someone/indic-qwen3",
                    output_dir=out_dir,
                    token="hf_test_token",
                )

            mock_load.assert_called_once()
            reloaded = load_from_disk(str(out_dir))
            self.assertEqual(set(reloaded.keys()), {"train", "validation", "test", "test_english"})
            self.assertTrue((out_dir / "dataset_summary.json").is_file())
            validate_dataset(reloaded["train"], "train")
            train_msgs = ensure_conversational_dataset(reloaded["train"], "train", verbose=False)
            self.assertEqual(train_msgs.column_names, ["messages"])

            # Second pull without force skips network reload cleanly
            with patch("data.hub_sync.load_dataset") as mock_load_skip:
                pull_prepared_dataset_from_hub(
                    repo_id="someone/indic-qwen3",
                    output_dir=out_dir,
                )
            mock_load_skip.assert_not_called()

    def test_push_raises_when_dataset_missing(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            with self.assertRaises(FileNotFoundError):
                push_prepared_dataset_to_hub(
                    repo_id="someone/indic-qwen3",
                    data_dir=Path(tmp_dir) / "nonexistent",
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)
