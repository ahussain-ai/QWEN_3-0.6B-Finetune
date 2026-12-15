"""Low-disk column-projected Parquet streaming loader for ai4bharat/indic-align."""

from contextlib import contextmanager
import math
from pathlib import Path
import time

from datasets import Dataset
from huggingface_hub import HfApi, HfFileSystem
import pyarrow.parquet as pq

from data.selection import _resolve_language_entry, parse_languages_spec, parse_samples_per_lang_cat_spec
from data.validate_dataset import compute_batch_token_stats, has_non_empty_assistant

INDIC_ALIGN_REPO_ID = "ai4bharat/indic-align"

# Clean multi-language instruct subsets by default (excludes toxic subsets and 74M-row IndoWordNet
# unless explicitly requested via QWEN_DATASET_CONFIGS / --dataset-configs).
DEFAULT_INDIC_ALIGN_CONFIGS = (
    "Dolly_T",
    "Indic_ShareLlama",
    "OpenAssistant_T",
    "WikiHow",
    "Wiki_Conv",
    "Wiki_Chat",
)

CONFIG_TO_REPO_PREFIX = {
    "Indic_ShareLlama": "indicalign-instruct/indicsharellama/",
    "Dolly_T": "indicalign-instruct/dolly/",
    "OpenAssistant_T": "indicalign-instruct/oasst/",
    "WikiHow": "indicalign-instruct/wikihow/",
    "IndoWordNet": "indicalign-instruct/indowordnet/",
    "Anudesh": "indicalign-instruct/anudesh/",
    "Wiki_Conv": "indicalign-instruct/wiki_conv/",
    "Wiki_Chat": "indicalign-instruct/wiki_chat/",
    "HHRLHF_T": "indicalign-toxic/hhrlhf/",
    "Toxic_Matrix": "indicalign-toxic/toxicmatrix/",
}

_CONFIG_LOOKUP = {k.lower(): k for k in CONFIG_TO_REPO_PREFIX}
_DISALLOWED_TEMPLATE_TOKENS = ("<|im_start|>", "<|im_end|>", "<|endoftext|>")

ISO_TO_FLORES_NATIVE = {
    "as": "asm_Beng",
    "bn": "ben_Beng",
    "en": "eng_Latn",
    "gu": "guj_Gujr",
    "hi": "hin_Deva",
    "kn": "kan_Knda",
    "ml": "mal_Mlym",
    "mr": "mar_Deva",
    "ne": "npi_Deva",
    "or": "ory_Orya",
    "pa": "pan_Guru",
    "sa": "san_Deva",
    "ta": "tam_Taml",
    "te": "tel_Telu",
    "ur": "urd_Arab",
}

ISO_TO_FLORES_ROMANIZED = {
    "as": "asm_Latn",
    "bn": "ben_Latn",
    "gu": "guj_Latn",
    "hi": "hin_Latn",
    "kn": "kan_Latn",
    "ml": "mal_Latn",
    "mr": "mar_Latn",
    "ne": "npi_Latn",
    "or": "ory_Latn",
    "pa": "pan_Latn",
    "sa": "san_Latn",
    "ta": "tam_Latn",
    "te": "tel_Latn",
    "ur": "urd_Latn",
}

FLORES_TO_ISO = {v: k for k, v in ISO_TO_FLORES_NATIVE.items()}
FLORES_ROMANIZED_TO_ISO = {v: k for k, v in ISO_TO_FLORES_ROMANIZED.items()}


def is_indic_align_source(source):
    """Return True if source refers to the multi-config ai4bharat/indic-align repo."""
    if not source:
        return False
    norm = str(source).strip().rstrip("/").lower()
    if norm.startswith("hf://datasets/"):
        norm = norm[len("hf://datasets/") :]
    return norm == INDIC_ALIGN_REPO_ID


def normalize_indic_align_configs(configs):
    """Validate and resolve requested IndicAlign subset names."""
    parsed = parse_languages_spec(configs)
    if not parsed:
        return list(DEFAULT_INDIC_ALIGN_CONFIGS)
    resolved = []
    seen = set()
    for name in parsed:
        key = name.lower()
        if key not in _CONFIG_LOOKUP:
            raise ValueError(
                f"Unknown ai4bharat/indic-align config {name!r}. "
                f"Supported configs: {list(CONFIG_TO_REPO_PREFIX.keys())}"
            )
        canonical = _CONFIG_LOOKUP[key]
        if canonical not in seen:
            seen.add(canonical)
            resolved.append(canonical)
    return resolved


def interactions_to_messages(raw_interactions):
    """Convert IndicAlign pair lists ([[u, a], ...]) or flat turns ([u, a, ...]) to messages."""
    if not isinstance(raw_interactions, (list, tuple)) or not raw_interactions:
        return None

    first = raw_interactions[0]
    messages = []

    if isinstance(first, dict):
        for turn in raw_interactions:
            if not isinstance(turn, dict):
                return None
            role = str(turn.get("role", turn.get("from", ""))).strip().lower()
            content = str(turn.get("content", turn.get("value", "")) or "").strip()
            if role in {"human", "user"}:
                role = "user"
            elif role in {"gpt", "assistant", "model", "bot"}:
                role = "assistant"
            if role not in {"system", "user", "assistant"} or not content:
                return None
            if any(tok in content for tok in _DISALLOWED_TEMPLATE_TOKENS):
                return None
            messages.append({"role": role, "content": content})
    elif isinstance(first, (list, tuple)):
        for pair in raw_interactions:
            if not isinstance(pair, (list, tuple)) or len(pair) < 2:
                return None
            user_text = str(pair[0] or "").strip() if pair[0] is not None else ""
            asst_text = str(pair[1] or "").strip() if pair[1] is not None else ""
            if not user_text or not asst_text:
                return None
            if any(
                tok in text
                for text in (user_text, asst_text)
                for tok in _DISALLOWED_TEMPLATE_TOKENS
            ):
                return None
            messages.append({"role": "user", "content": user_text})
            messages.append({"role": "assistant", "content": asst_text})
    else:
        if len(raw_interactions) < 2 or len(raw_interactions) % 2 != 0:
            return None
        for idx in range(0, len(raw_interactions), 2):
            u_raw = raw_interactions[idx]
            a_raw = raw_interactions[idx + 1]
            user_text = str(u_raw or "").strip() if u_raw is not None else ""
            asst_text = str(a_raw or "").strip() if a_raw is not None else ""
            if not user_text or not asst_text:
                return None
            if any(
                tok in text
                for text in (user_text, asst_text)
                for tok in _DISALLOWED_TEMPLATE_TOKENS
            ):
                return None
            messages.append({"role": "user", "content": user_text})
            messages.append({"role": "assistant", "content": asst_text})

    if not messages or not has_non_empty_assistant(messages):
        return None
    return messages


def resolve_wide_language_columns(
    available_columns,
    languages=None,
    include_romanized=False,
):
    """Map Parquet Flores-200 column names to canonical ISO language codes."""
    avail_set = set(available_columns)
    avail_lower = {c.lower(): c for c in available_columns}
    parsed_langs = parse_languages_spec(languages)

    mapping = {}
    if parsed_langs is None:
        # Default all native Indic columns (excluding eng_Latn unless explicitly asked)
        for iso, flores in ISO_TO_FLORES_NATIVE.items():
            if iso == "en":
                continue
            if flores in avail_set:
                mapping[flores] = iso
            if include_romanized:
                rom = ISO_TO_FLORES_ROMANIZED.get(iso)
                if rom and rom in avail_set:
                    mapping[rom] = iso
        return mapping

    for req in parsed_langs:
        req_low = req.lower()
        if req_low in ISO_TO_FLORES_NATIVE:
            native_col = ISO_TO_FLORES_NATIVE[req_low]
            if native_col in avail_set:
                mapping[native_col] = req_low
            if include_romanized:
                rom_col = ISO_TO_FLORES_ROMANIZED.get(req_low)
                if rom_col and rom_col in avail_set:
                    mapping[rom_col] = req_low
        elif req_low in avail_lower:
            exact_col = avail_lower[req_low]
            canonical = FLORES_TO_ISO.get(exact_col) or FLORES_ROMANIZED_TO_ISO.get(exact_col) or exact_col
            mapping[exact_col] = canonical
    return mapping


def _compute_per_config_stream_limits(
    languages,
    configs,
    samples_per_lang_cat,
    buffer_multiplier=2.5,
):
    """Compute buffered per-(language, config) caps to stop remote streaming early."""
    parsed_spec = parse_samples_per_lang_cat_spec(samples_per_lang_cat)
    if parsed_spec is None:
        return None

    eff_langs = parse_languages_spec(languages)
    if eff_langs is None:
        eff_langs = [k for k in ISO_TO_FLORES_NATIVE if k != "en"]

    num_configs = max(1, len(configs))
    limits = {}
    any_capped = False

    for lang in eff_langs:
        lang_low = lang.lower()
        canonical_lang = FLORES_TO_ISO.get(lang, FLORES_ROMANIZED_TO_ISO.get(lang, lang_low))
        lang_entry = _resolve_language_entry(canonical_lang, parsed_spec)
        if lang_entry is None:
            for cfg in configs:
                limits[(canonical_lang, cfg)] = None
            continue

        if isinstance(lang_entry, tuple):
            kind, val = lang_entry
            if kind == "count":
                any_capped = True
                if val == 0:
                    cap = 0
                else:
                    # Headroom covers MAX_LENGTH drops and cross-config shortfall redistribution.
                    ideal = math.ceil(val / num_configs)
                    cap = min(
                        val,
                        max(
                            int(math.ceil(ideal * buffer_multiplier)),
                            int(math.ceil(val * 0.5)),
                        ),
                    )
                for cfg in configs:
                    limits[(canonical_lang, cfg)] = cap
            else:
                for cfg in configs:
                    limits[(canonical_lang, cfg)] = None
            continue

        # Category dict
        if "total" in lang_entry:
            t_kind, t_val = lang_entry["total"]
            if t_kind == "count":
                any_capped = True
                if t_val == 0:
                    for cfg in configs:
                        limits[(canonical_lang, cfg)] = 0
                else:
                    for cfg in configs:
                        cfg_entry = lang_entry.get(cfg.lower())
                        if cfg_entry is None:
                            for w in ("*", "default"):
                                if w in lang_entry:
                                    cfg_entry = lang_entry[w]
                                    break
                        if cfg_entry is not None and cfg_entry[0] == "ratio":
                            est = math.ceil(t_val * cfg_entry[1] * buffer_multiplier)
                        else:
                            est = math.ceil((t_val / num_configs) * buffer_multiplier)
                        limits[(canonical_lang, cfg)] = min(t_val, max(1, est))
            else:
                for cfg in configs:
                    limits[(canonical_lang, cfg)] = None
            continue

        for cfg in configs:
            cfg_entry = lang_entry.get(cfg.lower())
            if cfg_entry is None:
                for w in ("*", "default"):
                    if w in lang_entry:
                        cfg_entry = lang_entry[w]
                        break
            if cfg_entry is not None and cfg_entry[0] == "count":
                any_capped = True
                limits[(canonical_lang, cfg)] = (
                    0
                    if cfg_entry[1] == 0
                    else int(math.ceil(cfg_entry[1] * buffer_multiplier))
                )
            else:
                limits[(canonical_lang, cfg)] = None

    return limits if any_capped else None


@contextmanager
def _open_parquet_file(fs, repo_id, rel_path):
    local_path = Path(rel_path)
    if local_path.is_file():
        yield pq.ParquetFile(str(local_path))
        return
    hf_uri = f"datasets/{repo_id}/{rel_path}"
    with fs.open(hf_uri, "rb") as fh:
        yield pq.ParquetFile(fh)


def _iter_parquet_batches_resilient(
    fs,
    repo_id,
    rel_path,
    columns,
    batch_size=512,
    max_retries=3,
):
    """Yield PyArrow RecordBatches from a remote/local Parquet file with retry recovery."""
    rows_yielded = 0
    attempt = 0
    while True:
        try:
            with _open_parquet_file(fs, repo_id, rel_path) as pf:
                seen = 0
                for batch in pf.iter_batches(batch_size=batch_size, columns=columns):
                    n = batch.num_rows
                    if seen + n <= rows_yielded:
                        seen += n
                        continue
                    if seen < rows_yielded:
                        offset = rows_yielded - seen
                        batch = batch.slice(offset)
                        seen += offset
                    rows_yielded += batch.num_rows
                    seen += batch.num_rows
                    yield batch
            break
        except Exception:
            attempt += 1
            if attempt > max_retries:
                raise
            time.sleep(min(2 * attempt, 5))


def _append_valid_candidates(
    cand_msgs,
    cand_langs,
    cfg,
    collected_for_cfg,
    stream_limits,
    all_messages,
    all_languages,
    all_categories,
    tokenizer=None,
    max_length=None,
    enable_thinking=False,
):
    if not cand_msgs:
        return
    if tokenizer is not None and max_length is not None:
        tot_toks, sup_toks, has_asst = compute_batch_token_stats(
            cand_msgs,
            tokenizer,
            enable_thinking=enable_thinking,
            max_length=max_length,
        )
        valid_iter = (
            (msgs, lang)
            for msgs, lang, tot, sup, has_a in zip(
                cand_msgs, cand_langs, tot_toks, sup_toks, has_asst
            )
            if has_a and sup > 0 and tot <= max_length
        )
    else:
        valid_iter = zip(cand_msgs, cand_langs)

    for msgs, lang in valid_iter:
        limit = stream_limits.get((lang, cfg)) if stream_limits else None
        cur_count = collected_for_cfg.get(lang, 0)
        if limit is not None and cur_count >= limit:
            continue
        all_messages.append(msgs)
        all_languages.append(lang)
        all_categories.append(cfg)
        collected_for_cfg[lang] = cur_count + 1


def load_indic_align_dataset(
    repo_id=INDIC_ALIGN_REPO_ID,
    configs=None,
    languages=None,
    samples_per_lang_cat=None,
    include_romanized=False,
    buffer_multiplier=2.5,
    batch_size=512,
    tokenizer=None,
    max_length=None,
    enable_thinking=False,
    shard_map_override=None,
    fs_override=None,
):
    """Stream only needed columns/shards from ai4bharat/indic-align without full download."""
    selected_configs = normalize_indic_align_configs(configs)
    parsed_langs = parse_languages_spec(languages)
    allowed_langs_lower = {l.lower() for l in parsed_langs} if parsed_langs else None

    if shard_map_override is not None:
        config_files = shard_map_override
    else:
        api = HfApi()
        repo_files = sorted(
            f for f in api.list_repo_files(repo_id, repo_type="dataset") if f.endswith(".parquet")
        )
        config_files = {}
        for cfg in selected_configs:
            prefix = CONFIG_TO_REPO_PREFIX[cfg]
            matched = [f for f in repo_files if f.startswith(prefix)]
            if not matched:
                raise RuntimeError(
                    f"No parquet shards found for '{repo_id}' config '{cfg}' under '{prefix}'."
                )
            config_files[cfg] = matched

    fs = fs_override or HfFileSystem()
    stream_limits = _compute_per_config_stream_limits(
        languages=parsed_langs,
        configs=selected_configs,
        samples_per_lang_cat=samples_per_lang_cat,
        buffer_multiplier=buffer_multiplier,
    )

    if stream_limits is None:
        print(
            "[indic_align] Warning: no per-language count limit set; streaming full selected "
            f"configs {selected_configs}. Set QWEN_SAMPLES_PER_LANGUAGE_PER_CATEGORY (e.g. 5000) "
            "to minimize bandwidth and memory.",
            flush=True,
        )

    all_messages = []
    all_languages = []
    all_categories = []

    for cfg in selected_configs:
        shards = config_files.get(cfg, [])
        collected_for_cfg = {}
        cfg_raw_rows = 0
        shards_touched = 0
        print(
            f"[indic_align] Streaming {cfg} ({len(shards)} shard(s))...",
            flush=True,
        )

        for shard_path in shards:
            with _open_parquet_file(fs, repo_id, shard_path) as pf_meta:
                schema_cols = pf_meta.schema_arrow.names
            shards_touched += 1

            if cfg == "Anudesh":
                if "interactions" not in schema_cols:
                    continue
                target_lang = "hi"
                if allowed_langs_lower is not None and target_lang not in allowed_langs_lower:
                    break
                limit = stream_limits.get((target_lang, cfg)) if stream_limits else None
                if limit == 0:
                    break
                collected_for_cfg.setdefault(target_lang, 0)
                for batch in _iter_parquet_batches_resilient(
                    fs, repo_id, shard_path, ["interactions"], batch_size=batch_size
                ):
                    cfg_raw_rows += batch.num_rows
                    cand_msgs, cand_langs = [], []
                    for raw_inter in batch.to_pydict()["interactions"]:
                        msgs = interactions_to_messages(raw_inter)
                        if msgs is not None:
                            cand_msgs.append(msgs)
                            cand_langs.append(target_lang)
                    _append_valid_candidates(
                        cand_msgs,
                        cand_langs,
                        cfg,
                        collected_for_cfg,
                        stream_limits,
                        all_messages,
                        all_languages,
                        all_categories,
                        tokenizer=tokenizer,
                        max_length=max_length,
                        enable_thinking=enable_thinking,
                    )
                    if limit is not None and collected_for_cfg[target_lang] >= limit:
                        break
                if limit is not None and collected_for_cfg[target_lang] >= limit:
                    break
                continue

            if cfg == "IndoWordNet":
                if "interactions" not in schema_cols or "language" not in schema_cols:
                    continue
                if stream_limits is not None:
                    relevant_langs = [
                        lang
                        for (lang, c_name), lim in stream_limits.items()
                        if c_name == cfg and (lim is None or collected_for_cfg.get(lang, 0) < lim)
                    ]
                    if not relevant_langs:
                        break

                # Stride across row groups when shards have thousands of small row groups
                # (IndoWordNet has ~9,685 row groups per shard sorted by language).
                pf_iwn_ctx = _open_parquet_file(fs, repo_id, shard_path)
                pf_iwn = pf_iwn_ctx.__enter__()
                try:
                    num_rgs = pf_iwn.num_row_groups
                    rg_step = max(1, num_rgs // 80) if num_rgs > 80 else 1
                    for rg_idx in range(0, num_rgs, rg_step):
                        attempt = 0
                        while True:
                            try:
                                tbl = pf_iwn.read_row_group(
                                    rg_idx, columns=["interactions", "language"]
                                )
                                break
                            except Exception:
                                attempt += 1
                                if attempt > 3:
                                    raise
                                time.sleep(min(2 * attempt, 5))
                                pf_iwn_ctx.__exit__(None, None, None)
                                pf_iwn_ctx = _open_parquet_file(fs, repo_id, shard_path)
                                pf_iwn = pf_iwn_ctx.__enter__()

                        cfg_raw_rows += tbl.num_rows
                        py_batch = tbl.to_pydict()
                        cand_msgs, cand_langs = [], []
                        for raw_inter, raw_lang in zip(
                            py_batch["interactions"], py_batch["language"]
                        ):
                            lang_val = str(raw_lang or "").strip().lower()
                            if not lang_val:
                                continue
                            if allowed_langs_lower is not None and lang_val not in allowed_langs_lower:
                                continue
                            limit = stream_limits.get((lang_val, cfg)) if stream_limits else None
                            if limit is not None and collected_for_cfg.get(lang_val, 0) >= limit:
                                continue
                            msgs = interactions_to_messages(raw_inter)
                            if msgs is None:
                                continue
                            cand_msgs.append(msgs)
                            cand_langs.append(lang_val)

                        _append_valid_candidates(
                            cand_msgs,
                            cand_langs,
                            cfg,
                            collected_for_cfg,
                            stream_limits,
                            all_messages,
                            all_languages,
                            all_categories,
                            tokenizer=tokenizer,
                            max_length=max_length,
                            enable_thinking=enable_thinking,
                        )

                        if stream_limits is not None and all(
                            lim is not None and collected_for_cfg.get(lang, 0) >= lim
                            for (lang, c_name), lim in stream_limits.items()
                            if c_name == cfg
                        ):
                            break
                finally:
                    pf_iwn_ctx.__exit__(None, None, None)

                if stream_limits is not None and all(
                    lim is not None and collected_for_cfg.get(lang, 0) >= lim
                    for (lang, c_name), lim in stream_limits.items()
                    if c_name == cfg
                ):
                    break
                continue

            # Wide parallel configs (Dolly_T, Indic_ShareLlama, OpenAssistant_T, WikiHow, Wiki_Conv, Wiki_Chat, ...)
            col_to_lang = resolve_wide_language_columns(
                schema_cols,
                languages=parsed_langs,
                include_romanized=include_romanized,
            )
            if not col_to_lang:
                raise ValueError(
                    f"[{repo_id}/{cfg}] None of requested languages {parsed_langs} matched "
                    f"schema columns {schema_cols}."
                )

            needed_cols = [
                col
                for col, lang in col_to_lang.items()
                if stream_limits is None
                or stream_limits.get((lang, cfg)) is None
                or collected_for_cfg.get(lang, 0) < stream_limits[(lang, cfg)]
            ]
            if not needed_cols:
                break

            for batch in _iter_parquet_batches_resilient(
                fs, repo_id, shard_path, needed_cols, batch_size=batch_size
            ):
                cfg_raw_rows += batch.num_rows
                py_batch = batch.to_pydict()
                cand_msgs, cand_langs = [], []
                for col in needed_cols:
                    lang = col_to_lang[col]
                    limit = stream_limits.get((lang, cfg)) if stream_limits else None
                    if limit is not None and collected_for_cfg.get(lang, 0) >= limit:
                        continue
                    for raw_turns in py_batch[col]:
                        msgs = interactions_to_messages(raw_turns)
                        if msgs is None:
                            continue
                        cand_msgs.append(msgs)
                        cand_langs.append(lang)

                _append_valid_candidates(
                    cand_msgs,
                    cand_langs,
                    cfg,
                    collected_for_cfg,
                    stream_limits,
                    all_messages,
                    all_languages,
                    all_categories,
                    tokenizer=tokenizer,
                    max_length=max_length,
                    enable_thinking=enable_thinking,
                )

                if stream_limits is not None and all(
                    stream_limits.get((col_to_lang[c], cfg)) is not None
                    and collected_for_cfg.get(col_to_lang[c], 0)
                    >= stream_limits[(col_to_lang[c], cfg)]
                    for c in col_to_lang
                ):
                    break

            if stream_limits is not None and all(
                stream_limits.get((col_to_lang[c], cfg)) is not None
                and collected_for_cfg.get(col_to_lang[c], 0)
                >= stream_limits[(col_to_lang[c], cfg)]
                for c in col_to_lang
            ):
                break

        total_cfg = sum(collected_for_cfg.values())
        print(
            f"[indic_align] {cfg}: read {cfg_raw_rows:,} row(s) across {shards_touched}/{len(shards)} "
            f"shard(s) -> collected {total_cfg:,} conversations across {len(collected_for_cfg)} language(s)",
            flush=True,
        )

    if not all_messages:
        raise ValueError(
            f"No valid conversations were collected from '{repo_id}' for configs={selected_configs} "
            f"and languages={parsed_langs}."
        )

    return Dataset.from_dict({
        "messages": all_messages,
        "language": all_languages,
        "category": all_categories,
    })
