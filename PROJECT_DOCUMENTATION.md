# Qwen3-1.7B IndicAlign SFT with English Replay — Project Documentation

This document explains how the `qwen3_finetuning` project works end to end: why each piece exists, how data flows from raw Hugging Face sources into `SFTTrainer`, how assistant-only loss masking and supervised-token replay balancing are implemented, and how to configure, verify, and run the pipeline.

---

## 1. Purpose and Design Goals

Fine-tuning a pretrained language model solely on translated or regional instruction data (IndicAlign across 10 Indian languages) causes catastrophic forgetting of general English reasoning and instruction-following. This repository addresses that while keeping the training stack simple and reproducible:

1. **Preserve IndicAlign intact**: Never downsample, alter, or leak English data into Indic validation or test splits.
2. **Curate clean English replay**: Filter `declare-lab/flan-mini` to remove malformed rows, non-English/translation tasks, code-heavy tasks, duplicates, and sequences longer than `MAX_LENGTH` (`512` tokens).
3. **Balance by supervised tokens, not row count**: English answers are typically shorter than IndicAlign answers (`~63.2` vs. `~172.6` supervised tokens per example), so mixing by row count under-allocates English gradient signal. The pipeline calibrates English selection by **supervised assistant token share** (default `8%`, targeting `5–10%`).
4. **Enforce ratio during training**: `InterleavedReplaySampler` distributes Indic and English examples evenly across every epoch so partial epochs, step windows, and early-stopped runs keep the configured ratio.
5. **Train with TRL `SFTTrainer` (`assistant_only_loss=True`)**: Only assistant responses contribute to the cross-entropy loss; system, user, and template header tokens are masked with `-100`.

---

## 2. Repository Structure

| Path | Role |
| :--- | :--- |
| [config.py](file:///d:/qwen3_finetuning/config.py) | Central `QWEN_*` environment-driven configuration (paths, English replay, tokenization, training, evaluation, early stopping). |
| [main.py](file:///d:/qwen3_finetuning/main.py) | Top-level training entry point; calls `training.engine.run_training()`. |
| [data/english_replay.py](file:///d:/qwen3_finetuning/data/english_replay.py) | Loads, inspects, normalizes, filters, deduplicates, Qwen3-validates, and samples English replay data (`declare-lab/flan-mini`). |
| [data/prepare_dataset.py](file:///d:/qwen3_finetuning/data/prepare_dataset.py) | Builds or loads IndicAlign splits, calibrates English replay by supervised-token share, merges `train`, isolates `validation`/`test`, and saves `DatasetDict` + `dataset_summary.json`. |
| [data/validate_dataset.py](file:///d:/qwen3_finetuning/data/validate_dataset.py) | Shared conversational helpers, Qwen3 offset-based token counting (`build_assistant_only_labels()`, `compute_batch_token_stats()`), `ensure_conversational_dataset()`, and CLI validator. |
| [training/replay_sampler.py](file:///d:/qwen3_finetuning/training/replay_sampler.py) | `InterleavedReplaySampler` (Bresenham epoch interleaving) and `summarize_replay_split()`. |
| [training/engine.py](file:///d:/qwen3_finetuning/training/engine.py) | `ReplayRatioSFTTrainer(SFTTrainer)` and `run_training()` (precision, warmup, checkpoint resume, early stopping, `test` & `test_english` evaluation, model export). |
| [hardware/smoke_test.py](file:///d:/qwen3_finetuning/hardware/smoke_test.py) | Single-batch CUDA forward/backward sanity check via TRL `SFTTrainer`. |
| [environment/dependencies.py](file:///d:/qwen3_finetuning/environment/dependencies.py) | Verifies required packages (`torch`, `transformers`, `datasets`, `accelerate`, `trl`, `pyarrow`, `numpy`, `pandas`, `tqdm`). |
| [environment/environment.py](file:///d:/qwen3_finetuning/environment/environment.py) | Reports Python, PyTorch, CUDA runtime, and GPU memory/compute capability. |
| [tests/test_english_replay.py](file:///d:/qwen3_finetuning/tests/test_english_replay.py) | Self-contained `unittest` suite covering normalization, filtering, masking, deduplication, ratio calibration, sampler, and TRL `SFTTrainer` consumption. |

---

## 3. End-to-End Pipeline Flowchart

```mermaid
flowchart TD
    A["IndicAlign Source (indicalign_sft_80k.jsonl)"] --> B{"INDIC_DATA_DIR exists?"}
    B -- "No" --> C["Split 90/5/5 (seed=42), normalize, tokenize <= 512"]
    B -- "Yes" --> D["Load existing IndicAlign splits untouched"]
    C --> E["Indic train / validation / test"]
    D --> E

    F["English Source (declare-lab/flan-mini)"] --> G["Load HF dataset (or parquet shard fallback)"]
    G --> H["Single-pass curation: schema, English-only, non-code, suitability"]
    H --> I["Deduplicate intra-English + against all Indic splits"]
    I --> J["Qwen3 batched tokenization & length <= 512 filter"]
    J --> K["Stratified sampling across 8 buckets (10k pool + 500 test_english)"]
    K --> L["Save separate English replay dataset (ENGLISH_OUTPUT_DIR)"]

    E --> M["Count Indic train supervised tokens (T_indic)"]
    L --> N["Compute target T_en = T_indic * r / (1 - r)"]
    M --> N
    N --> O["Select English prefix matching target supervised-token share"]

    O --> P["Merge & shuffle ONLY train (Indic + selected English)"]
    E --> Q["Keep validation & test strictly Indic-only (isolated)"]
    K --> R["Attach test_english as separate retention split"]

    P --> S["Save merged DatasetDict to DATA_DIR"]
    Q --> S
    R --> S

    S --> T["ensure_conversational_dataset(): keep only 'messages'"]
    T --> U["ReplayRatioSFTTrainer (TRL SFTTrainer, assistant_only_loss=True)"]
    U --> V["InterleavedReplaySampler: balance Indic/English across epoch"]
    V --> W["Train, validate, early stop, eval test & test_english, save FINAL_DIR"]
```

---

## 4. English Replay Curation & Filtering Funnel

`declare-lab/flan-mini` mixes general FLAN/CoT/Alpaca/ShareGPT tasks with programming datasets (`code_search`, `code_contest`, `apps`, `code_alpaca`) and multilingual/translation tasks (`wmt*`, `ted_translation`, `pib_translation`, `mickey_*`, etc.). Additionally, its dataset card YAML declares bare `dtype: list` for `conversations`, which raises `TypeError: list_() takes at least 1 positional argument (0 given)` in `datasets>=4`.

`data/english_replay.py` handles both issues:
1. **Parquet Shard Fallback**: If `load_dataset()` raises the `list_()` YAML error, `_try_load_parquet_fallback()` lists `data/*.parquet` via `HfApi` and loads shards directly (`chunk_0.parquet` holds `134,016` shuffled rows across `1,681` sources; set `QWEN_ENGLISH_LOAD_ALL_SHARDS=true` to load all 10 shards).
2. **Single-Pass Columnar Curation**: Stages 1–5 execute in one chunked pass (`batch_chunk=2048`) to avoid repeated Arrow row deserialization:

```mermaid
flowchart LR
    S0["Raw Shard\n134,016"] --> S1["1. Schema & Turns\n133,855"]
    S1 --> S2["2. English Filter\n121,148"]
    S2 --> S3["3. Non-Code Filter\n97,258"]
    S3 --> S4["4. Suitability Check\n97,075"]
    S4 --> S5["5. Dedup (Intra + Indic)\n96,213"]
    S5 --> S6["6. Qwen3 <= 512 Tokens\n22,572"]
    S6 --> S7["7. Stratified Pool\n10,000 train + 500 test"]
```

*(Counts above are from the verified `chunk_0.parquet` preprocessing run with `MAX_LENGTH=512`, `ENGLISH_MAX_SAMPLES=10000`, `ENGLISH_SEED=42`.)*

### Filter Rules Summary

| Stage | Function | What It Removes |
| :--- | :--- | :--- |
| Schema & Structure | `_extract_raw_messages()`, `_is_valid_turn_structure()` | Missing/unknown roles, non-alternating turns, trailing unanswered `user` turns, empty content, raw `<|im_start|>`/`<|im_end|>`/`<|endoftext|>` tokens. Preserves valid multi-turn dialogues. |
| English-Only | `is_english_conversation()` | Translation/multilingual task names (`translat`, `wmt`, `opus_paracrawl`, `mickey_`, `pib_`, `ted_`, etc.), non-Latin scripts (Indic, CJK, Arabic, Cyrillic, etc.), `> 3%` non-ASCII (`> 15` chars), and European stopword signatures. |
| Code Exclusion | `is_code_heavy_conversation()` | Code sources (`code_alpaca`, `code_search`, `code_contest`, `apps`, `conala`, `splash`, `mbpp`, `humaneval`, `sql`), fenced blocks (```` ``` ````), and high density of programming syntax (`def`, `class`, `import`, `SELECT ... FROM`, `;`/`{`/`}`). |
| Suitability | `is_suitable_conversation()` | Null/replacement chars (`\x00`, `\ufffd`), punctuation-only assistant replies, and exact user-to-assistant echoes. |
| Deduplication | `conversation_fingerprint()` | Canonical SHA-256 of normalized `(role, whitespace-collapsed lowercase content)` removing intra-English duplicates and any overlap with IndicAlign `train`/`validation`/`test`. |
| Length & Mask | `compute_batch_token_stats()` | Sequences `> MAX_LENGTH` (`512`) or `0` supervised assistant tokens under the `Qwen/Qwen3-1.7B` chat template. |

### Stratified Category Sampling (`sample_english_indices`)

When `ENGLISH_SAMPLING_STRATEGY=stratified` (default), examples are grouped into 8 source buckets (`alpaca`, `cot`, `flan_other`, `natural_instructions`, `nlu`, `qa`, `sharegpt`, `summarization`), shuffled per bucket with `ENGLISH_SEED=42`, and emitted in **round-robin order**. Because `select_english_by_supervised_tokens()` selects a prefix of this ordered pool, both the 10k pool and the merged `train` subset remain balanced across all 8 categories:

| Category Bucket | 10k English Pool (`train`) | Merged `train` Subset (`2,395`) |
| :--- | :---: | :---: |
| `alpaca` | 1,257 | 300 |
| `cot` | 1,257 | 300 |
| `flan_other` | 1,257 | 300 |
| `natural_instructions` | 1,257 | 299 |
| `nlu` | 1,257 | 299 |
| `qa` | 1,257 | 299 |
| `sharegpt` | 1,201 | 299 |
| `summarization` | 1,257 | 299 |

---

## 5. Supervised-Token Ratio Calibration & Training-Time Sampling

### Token-Share Calculation (`select_english_by_supervised_tokens`)

Given total IndicAlign `train` supervised assistant tokens $T_{\text{indic}}$ and target English supervised-token share $r = \text{ENGLISH\_REPLAY\_RATIO} \in (0, 1)$ (default `0.08`):

$$T_{\text{en}}^{\text{target}} = T_{\text{indic}} \cdot \frac{r}{1 - r}$$

For the observed IndicAlign `train` split ($10{,}087$ examples, $T_{\text{indic}} = 1{,}741{,}499$ supervised tokens) and $r = 0.08$:

$$T_{\text{en}}^{\text{target}} = 1{,}741{,}499 \times \frac{0.08}{0.92} \approx 151{,}435 \text{ supervised tokens}$$

Selecting the prefix of the stratified English pool stops at **`2,395` English examples** (`151,437` supervised tokens), yielding:
- **Sample share**: $2{,}395 / 12{,}482 = 19.19\%$ of training rows
- **Supervised-token share**: $151{,}437 / 1{,}892{,}936 = \mathbf{8.00\%}$ (`0.080001`)

### Interleaved Epoch Sampling (`InterleavedReplaySampler`)

During training, `ReplayRatioSFTTrainer` overrides `_get_train_sampler()` to use `InterleavedReplaySampler` (when `ENGLISH_REPLAY_ENFORCE_SAMPLER=true` and `PACKING=false`):
1. At each epoch start, Indic and English index lists are shuffled independently using `random.Random(seed + epoch)`.
2. A Bresenham error-accumulation loop interleaves English indices evenly across the full epoch so every example is visited **once per epoch** without duplication, while every training window keeps the target ratio.
3. Verified quarter-epoch English supervised-token shares across the `12,482`-row `train` split: `[0.0893, 0.0829, 0.0658, 0.0819]`.

---

## 6. Assistant-Only Loss Masking & Training Flow

The project separates **token counting during preprocessing** from **loss masking during training**:
- **Preprocessing**: `build_assistant_only_labels()` and `compute_batch_token_stats()` in [data/validate_dataset.py](file:///d:/qwen3_finetuning/data/validate_dataset.py) measure exact token counts for filtering and ratio calibration, storing raw conversational `messages` (never pre-tokenized `input_ids` or `labels`) on disk.
- **Training**: `ensure_conversational_dataset()` strips metadata (`domain`, `total_tokens`, `supervised_tokens`) so TRL's `SFTTrainer` (`assistant_only_loss=True`) handles all tokenization, truncation (`max_length=512`), padding (`pad_to_multiple_of=8`), and `-100` label masking natively (`trl>=0.17.0`; verified with `trl==1.14.2`, which provides Qwen3's training chat template via `get_training_chat_template`).

```mermaid
sequenceDiagram
    participant Main as main.py / run_training()
    participant Val as validate_dataset.py
    participant Trainer as ReplayRatioSFTTrainer (SFTTrainer)
    participant Sampler as InterleavedReplaySampler
    participant Eval as Evaluate & Export

    Main->>Val: Load & validate train, val (Indic), test (Indic), test_english
    Main->>Val: Read replay_stats, strip to 'messages' column
    Main->>Trainer: Init SFTConfig(assistant_only_loss=True, lr=1e-5, cosine)
    Trainer->>Trainer: Tokenize conversations & apply -100 non-assistant mask
    Main->>Trainer: Assert sample 0 has masked (-100) and supervised tokens
    Main->>Trainer: trainer.train(resume_from_checkpoint)
    loop Each Epoch
        Trainer->>Sampler: Request deterministic interleaved indices
        Sampler-->>Trainer: Balanced Indic + English sequence
    end
    Trainer->>Eval: EarlyStoppingCallback on Indic validation eval_loss
    Main->>Eval: Evaluate test (Indic) and test_english
    Main->>Eval: Save metrics + best model + tokenizer to FINAL_DIR
```

---

## 7. Verified Dataset & Test Benchmarks

### Observed From-Scratch Dataset Statistics (`Qwen/Qwen3-1.7B`, `MAX_LENGTH=512`)

| Split | Examples | Source Composition | Supervised Tokens | Notes |
| :--- | :---: | :--- | :---: | :--- |
| `train` | 12,482 | 10,087 Indic + 2,395 English | 1,892,936 (`8.00%` English) | `0` English duplicates; `0` overlap with `validation`/`test` |
| `validation` | 544 | 100% IndicAlign | 93,834 | Strictly isolated (zero English leakage) |
| `test` | 545 | 100% IndicAlign | 87,793 | Strictly isolated (zero English leakage) |
| `test_english` | 500 | 100% `flan-mini` (disjoint) | — | Optional English retention evaluation |

### Verified Checks
- `.\slm\Scripts\python.exe -m environment.dependencies`: Passed (`torch 2.14.1+cu130`, `transformers 5.20.2`, `datasets 5.0.1`, `accelerate 1.15.0`, `trl 1.14.2`, `pyarrow 23.0.1`, `numpy 2.2.6`, `pandas 2.3.3`, `tqdm 4.70.1`).
- `.\slm\Scripts\python.exe -m unittest tests.test_english_replay -v`: **7/7 passed** (normalization, filters, Qwen3 assistant masking, env overrides, error handling, from-scratch isolation/dedup/ratio/sampler, and live `ReplayRatioSFTTrainer` + `assistant_only_loss=True` dataloader check).
- `hardware/smoke_test.py` (`Qwen/Qwen3-0.6B`, `cuda:0` RTX 3050 Laptop GPU 4.00 GiB): Forward & backward pass passed (`Labels: masked=15, supervised=9`, `310/310` parameters with finite non-zero gradients).

> **Hardware Note**: Full-parameter AdamW training of `Qwen/Qwen3-1.7B` in `main.py` requires substantially more than 4 GiB VRAM. Prepare and validate datasets locally if desired, then run full `main.py` training on a GPU with sufficient VRAM (e.g., 24 GB+ cloud/Kaggle GPU).

---

## 8. Quickstart Commands & Configuration

```powershell
# 1. Verify environment & GPU
.\slm\Scripts\python.exe -m environment.dependencies
.\slm\Scripts\python.exe -m environment.environment

# 2. Inspect active config (override any setting via QWEN_* env vars)
.\slm\Scripts\python.exe config.py

# 3. Prepare English replay & merged dataset from scratch
.\slm\Scripts\python.exe -m data.prepare_dataset

# 4. Validate splits & run unit tests
.\slm\Scripts\python.exe -m data.validate_dataset
.\slm\Scripts\python.exe -m unittest tests.test_english_replay -v

# 5. Pre-flight single-batch GPU smoke test
.\slm\Scripts\python.exe -m hardware.smoke_test --model-name Qwen/Qwen3-1.7B --data-dir .\data\indic_sft_with_english_replay

# 6. Run full single-GPU training + Indic/English test evaluation
.\slm\Scripts\python.exe main.py
```

Key environment overrides (all defined in [config.py](file:///d:/qwen3_finetuning/config.py)):
- **Replay controls**: `QWEN_ENGLISH_DATASET_SOURCE` (`declare-lab/flan-mini`), `QWEN_ENGLISH_MAX_SAMPLES` (`10000`), `QWEN_ENGLISH_REPLAY_RATIO` (`0.08`), `QWEN_ENGLISH_SAMPLING_STRATEGY` (`stratified`), `QWEN_ENGLISH_SEED` (`42`), `QWEN_ENGLISH_REPLAY_ENFORCE_SAMPLER` (`true`).
- **Paths**: `QWEN_INDIC_DATA_DIR` (`./data/indic_sft_assistant_only`), `QWEN_ENGLISH_OUTPUT_DIR` (`./data/english_replay_flan_mini`), `QWEN_DATA_DIR` (`./data/indic_sft_with_english_replay`), `QWEN_ENGLISH_DATASET_CACHE_DIR` (`./data/cache`), `QWEN_OUTPUT_DIR`, `QWEN_FINAL_DIR`.
- **Runtime**: `QWEN_DATALOADER_NUM_WORKERS` (`0` on Windows, `2` on POSIX), `QWEN_PRECISION` (`auto`), `QWEN_RESUME_FROM_CHECKPOINT` (`""` or `auto`), `QWEN_EARLY_STOPPING_PATIENCE` (`3`).

---

## 9. References

1. **Qwen3 Model & Tokenizer**: Qwen Team, *Qwen3 Technical Report* (2025) — https://huggingface.co/Qwen/Qwen3-1.7B
2. **IndicAlign / Indic SFT Mini Dataset**: AI4Bharat *IndicAlign* / `adityabanerjee13/indic-sft-mini` — https://huggingface.co/datasets/adityabanerjee13/indic-sft-mini
3. **Flan-mini Dataset & Flacuna**: Ghosal et al., *Flacuna: Unleashing the Problem Solving Power of Vicuna using FLAN Fine-Tuning* (2023), arXiv:2307.02053 — https://arxiv.org/abs/2307.02053 and https://huggingface.co/datasets/declare-lab/flan-mini
4. **Longpre et al., *The Flan Collection: Designing Data and Methods for Effective Instruction Tuning*** (ICML 2023) — https://arxiv.org/abs/2301.13688
5. **TRL `SFTTrainer` & Assistant-Only Loss**: Hugging Face TRL Documentation — https://huggingface.co/docs/trl/sft_trainer
6. **Transformers & Chat Templates**: Hugging Face Transformers Documentation — https://huggingface.co/docs/transformers/chat_templating
7. **Hugging Face Datasets**: Hugging Face Datasets Documentation — https://huggingface.co/docs/datasets
