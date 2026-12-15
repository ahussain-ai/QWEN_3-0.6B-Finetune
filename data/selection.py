"""Language and per-language-per-category dataset selection helpers."""

from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import random

from datasets import Dataset

_LANGUAGE_FALLBACK_COLUMNS = ("language", "lang", "language_code", "iso_code")
_CATEGORY_FALLBACK_COLUMNS = (
    "category",
    "task",
    "task_name",
    "dataset",
    "subset",
    "source",
    "sub_dataset",
)


def parse_languages_spec(raw):
    """Normalize a list or comma-separated string of language codes/names."""
    if raw is None:
        return None
    if isinstance(raw, str):
        text = raw.strip()
        if not text or text.lower() in {"all", "*"}:
            return None
        if text.startswith("["):
            raw = json.loads(text)
        else:
            raw = [part.strip() for part in text.split(",")]
    if not isinstance(raw, (list, tuple, set)):
        raise ValueError(
            f"languages must be a list or comma-separated string, got {type(raw).__name__}."
        )
    cleaned = []
    seen = set()
    for item in raw:
        val = str(item).strip()
        if not val:
            continue
        key = val.lower()
        if key not in seen:
            seen.add(key)
            cleaned.append(val)
    return cleaned or None


def _is_parsed_scalar(val):
    return (
        isinstance(val, tuple)
        and len(val) == 2
        and val[0] in {"count", "ratio"}
        and isinstance(val[1], (int, float))
    )


def _parse_scalar_quota(val, context="samples_per_language_per_category"):
    """Parse an int count or percentage/ratio ('25%' or 0.25) into a tagged tuple."""
    if _is_parsed_scalar(val):
        return val
    if isinstance(val, bool):
        raise ValueError(f"{context} cannot be a bool.")
    if isinstance(val, int):
        if val < 0:
            raise ValueError(f"{context} count must be >= 0, got {val}.")
        return ("count", val)
    if isinstance(val, float):
        if not (0.0 <= val <= 1.0):
            raise ValueError(f"{context} ratio float must be in [0.0, 1.0], got {val}.")
        return ("ratio", val)
    if isinstance(val, str):
        text = val.strip()
        if text.endswith("%"):
            pct = float(text[:-1].strip())
            if not (0.0 <= pct <= 100.0):
                raise ValueError(f"{context} percentage must be in [0%, 100%], got {val!r}.")
            return ("ratio", pct / 100.0)
        if text.lstrip("-").isdigit():
            num = int(text)
            if num < 0:
                raise ValueError(f"{context} count must be >= 0, got {num}.")
            return ("count", num)
        num_f = float(text)
        if not (0.0 <= num_f <= 1.0):
            raise ValueError(f"{context} ratio must be in [0.0, 1.0], got {val!r}.")
        return ("ratio", num_f)
    raise ValueError(
        f"{context} must be an int, float in [0, 1], or percentage string (e.g. '25%'), got {val!r}."
    )


def parse_samples_per_lang_cat_spec(raw):
    """Normalize per-language / per-category sample specs from None, scalar, JSON, or dict."""
    if raw is None:
        return None
    if _is_parsed_scalar(raw):
        return raw
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return None
        if text.startswith("{"):
            raw = json.loads(text)
        else:
            return _parse_scalar_quota(text)

    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return _parse_scalar_quota(raw)

    if not isinstance(raw, dict):
        raise ValueError(
            "samples_per_language_per_category must be an int, percentage, dict, or JSON string."
        )

    normalized = {}
    for lang_key, lang_val in raw.items():
        l_norm = str(lang_key).strip().lower()
        if not l_norm:
            continue
        if isinstance(lang_val, dict):
            cat_map = {}
            for cat_key, cat_val in lang_val.items():
                c_norm = str(cat_key).strip().lower()
                if not c_norm:
                    continue
                cat_map[c_norm] = _parse_scalar_quota(
                    cat_val, context=f"({lang_key!r}, {cat_key!r})"
                )
            normalized[l_norm] = cat_map
        else:
            normalized[l_norm] = _parse_scalar_quota(
                lang_val, context=f"language '{lang_key}'"
            )
    return normalized or None


def load_dataset_selection_config(
    dataset_config_file=None,
    languages=None,
    samples_per_lang_cat=None,
    language_column=None,
    category_column=None,
    configs=None,
    fallback_languages=None,
    fallback_samples_per_lang_cat=None,
    fallback_language_column="language",
    fallback_category_column="category",
    fallback_configs=None,
):
    """Load optional JSON dataset config and merge with explicit overrides and defaults.

    Precedence: explicit args > JSON config file > config.py fallback defaults.
    """
    file_cfg = {}
    if dataset_config_file:
        cfg_path = Path(dataset_config_file)
        if not cfg_path.is_file():
            raise FileNotFoundError(
                f"Dataset config file does not exist: {dataset_config_file}"
            )
        file_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        if not isinstance(file_cfg, dict):
            raise ValueError(
                f"Dataset config file '{dataset_config_file}' must contain a JSON object."
            )

    if languages is not None:
        raw_languages = languages
    elif "languages" in file_cfg:
        raw_languages = file_cfg.get("languages")
    else:
        raw_languages = fallback_languages

    if samples_per_lang_cat is not None:
        raw_samples = samples_per_lang_cat
    elif "samples_per_language_per_category" in file_cfg:
        raw_samples = file_cfg.get("samples_per_language_per_category")
    else:
        raw_samples = fallback_samples_per_lang_cat

    if configs is not None:
        raw_configs = configs
    elif "configs" in file_cfg:
        raw_configs = file_cfg.get("configs")
    else:
        raw_configs = fallback_configs

    resolved_lang_col = (
        language_column
        or file_cfg.get("language_column")
        or fallback_language_column
        or "language"
    )
    resolved_cat_col = (
        category_column
        or file_cfg.get("category_column")
        or fallback_category_column
        or "category"
    )

    return {
        "languages": parse_languages_spec(raw_languages),
        "samples_per_language_per_category": parse_samples_per_lang_cat_spec(raw_samples),
        "configs": parse_languages_spec(raw_configs),
        "language_column": str(resolved_lang_col).strip(),
        "category_column": str(resolved_cat_col).strip(),
    }


def detect_metadata_column(column_names, preferred, fallbacks):
    """Return matching column name from preferred or fallback candidates."""
    cols = list(column_names)
    lower_map = {col.lower(): col for col in cols}
    candidates = []
    if preferred:
        candidates.append(preferred)
    for fb in fallbacks:
        if fb not in candidates:
            candidates.append(fb)
    for cand in candidates:
        if cand in cols:
            return cand
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


def _resolve_language_entry(language, parsed_spec):
    """Return the parsed spec entry (scalar tuple or category dict) for a language."""
    if parsed_spec is None:
        return None
    if isinstance(parsed_spec, tuple):
        return parsed_spec

    lang_key = str(language or "").strip().lower()
    lang_aliases = ["en", "english"] if lang_key in {"en", "english"} else [lang_key]
    for alias in lang_aliases:
        if alias in parsed_spec:
            return parsed_spec[alias]
    for wildcard in ("*", "default"):
        if wildcard in parsed_spec:
            return parsed_spec[wildcard]
    return None


def _resolve_target_total(scalar_spec, total_available, quota_scale=1.0):
    kind, val = scalar_spec
    if kind == "count":
        if val == 0 or total_available == 0:
            return 0
        scaled = max(1, int(round(val * quota_scale))) if quota_scale != 1.0 else val
        return min(total_available, scaled)
    if val == 0.0 or total_available == 0:
        return 0
    return min(total_available, max(1, int(round(total_available * val))))


def allocate_even_waterfill(category_counts, target_total):
    """Distribute target_total evenly across categories, redistributing shortfalls.

    If a category has fewer samples than the fair share, all of its samples are
    taken and the remaining budget is redistributed evenly across the rest.
    """
    if not category_counts:
        return {}
    total_avail = sum(category_counts.values())
    budget = min(max(0, int(target_total)), total_avail)
    if budget == 0:
        return {cat: 0 for cat in category_counts}

    ordered = sorted(category_counts.items(), key=lambda item: (item[1], item[0]))
    alloc = {}
    remaining_budget = budget
    n = len(ordered)

    for idx, (cat, avail) in enumerate(ordered):
        rem_cats = n - idx
        base = remaining_budget // rem_cats
        if avail <= base:
            alloc[cat] = avail
            remaining_budget -= avail
        else:
            extra = remaining_budget % rem_cats
            for j in range(idx, n):
                c_name, _ = ordered[j]
                alloc[c_name] = base + (1 if (j - idx) < extra else 0)
            break
    return alloc


def allocate_weighted_waterfill(category_counts, target_total, weights):
    """Distribute target_total across categories proportional to weights with water-filling."""
    if not category_counts:
        return {}
    total_avail = sum(category_counts.values())
    budget = min(max(0, int(target_total)), total_avail)
    if budget == 0:
        return {cat: 0 for cat in category_counts}

    active = {cat: max(0.0, float(weights.get(cat, 0.0))) for cat in category_counts}
    # If all weights are zero, fall back to even distribution.
    if sum(active.values()) <= 0.0:
        return allocate_even_waterfill(category_counts, budget)

    alloc = {}
    remaining_budget = budget
    while active and remaining_budget > 0:
        weight_sum = sum(active.values())
        if weight_sum <= 0.0:
            break
        newly_saturated = []
        ideal = {}
        for cat, w in active.items():
            share = remaining_budget * (w / weight_sum)
            ideal[cat] = share
            if category_counts[cat] <= math.floor(share):
                newly_saturated.append(cat)

        if newly_saturated:
            for cat in newly_saturated:
                taken = category_counts[cat]
                alloc[cat] = taken
                remaining_budget -= taken
                del active[cat]
            continue

        # No remaining active category is saturated by floor(share); distribute remainder.
        remainders = []
        for cat in sorted(active.keys()):
            floored = min(category_counts[cat], int(math.floor(ideal[cat])))
            alloc[cat] = floored
            remainders.append((ideal[cat] - floored, cat))

        leftover = remaining_budget - sum(alloc[c] for c in active)
        remainders.sort(key=lambda item: (-item[0], item[1]))
        for _, cat in remainders:
            if leftover <= 0:
                break
            if alloc[cat] < category_counts[cat]:
                alloc[cat] += 1
                leftover -= 1
        remaining_budget = leftover
        break

    for cat in category_counts:
        alloc.setdefault(cat, 0)
    return alloc


def allocate_language_category_quotas(category_counts, lang_entry, quota_scale=1.0):
    """Compute target sample counts for every category within one language."""
    if lang_entry is None:
        return dict(category_counts)

    total_avail = sum(category_counts.values())
    if isinstance(lang_entry, tuple):
        target = _resolve_target_total(lang_entry, total_avail, quota_scale=quota_scale)
        return allocate_even_waterfill(category_counts, target)

    # Category dictionary
    if "total" in lang_entry:
        target = _resolve_target_total(
            lang_entry["total"], total_avail, quota_scale=quota_scale
        )
        raw_weights = {}
        unspecified = []
        specified_ratio_sum = 0.0
        for cat in category_counts:
            cat_key = cat.lower()
            spec = lang_entry.get(cat_key)
            if spec is None:
                for wildcard in ("*", "default"):
                    if wildcard in lang_entry:
                        spec = lang_entry[wildcard]
                        break
            if spec is None:
                unspecified.append(cat)
            else:
                _, w_val = spec
                raw_weights[cat] = float(w_val)
                if spec[0] == "ratio":
                    specified_ratio_sum += float(w_val)

        if not raw_weights:
            return allocate_even_waterfill(category_counts, target)
        if unspecified:
            rem_weight = max(0.0, 1.0 - specified_ratio_sum) / len(unspecified)
            for cat in unspecified:
                raw_weights[cat] = rem_weight
        return allocate_weighted_waterfill(category_counts, target, raw_weights)

    alloc = {}
    for cat, avail in category_counts.items():
        cat_key = cat.lower()
        spec = lang_entry.get(cat_key)
        if spec is None:
            for wildcard in ("*", "default"):
                if wildcard in lang_entry:
                    spec = lang_entry[wildcard]
                    break
        if spec is None:
            alloc[cat] = avail
        else:
            alloc[cat] = _resolve_target_total(spec, avail, quota_scale=quota_scale)
    return alloc


def has_english_quota_override(samples_spec):
    """Return True if parsed samples_spec explicitly defines caps for 'en' or 'english'."""
    if not isinstance(samples_spec, dict):
        return False
    return "en" in samples_spec or "english" in samples_spec


def extract_language_and_category(
    dataset,
    language_column="language",
    category_column="category",
    default_language="unknown",
    default_category="default",
):
    """Extract normalized (languages, categories) lists plus detected source columns."""
    lang_col = detect_metadata_column(
        dataset.column_names, language_column, _LANGUAGE_FALLBACK_COLUMNS
    )
    cat_col = detect_metadata_column(
        dataset.column_names, category_column, _CATEGORY_FALLBACK_COLUMNS
    )

    n = len(dataset)
    if lang_col:
        languages = [
            str(val).strip() if val is not None and str(val).strip() else default_language
            for val in dataset[lang_col]
        ]
    else:
        languages = [default_language] * n

    if cat_col:
        categories = [
            str(val).strip() if val is not None and str(val).strip() else default_category
            for val in dataset[cat_col]
        ]
    else:
        categories = [default_category] * n

    return languages, categories, lang_col, cat_col


def _fast_select(dataset, indices):
    """Select row indices via PyArrow table.take() when unindexed to avoid slow flatten_indices."""
    if getattr(dataset, "_indices", None) is None and hasattr(dataset.data, "table"):
        return Dataset(dataset.data.table.take(indices))
    return dataset.select(indices)


def ensure_language_category_columns(
    dataset,
    language_column="language",
    category_column="category",
    default_language="indic",
    default_category="default",
):
    """Return dataset with canonical 'language' and 'category' string columns."""
    languages, categories, detected_lang_col, detected_cat_col = extract_language_and_category(
        dataset,
        language_column=language_column,
        category_column=category_column,
        default_language=default_language,
        default_category=default_category,
    )
    if (
        detected_lang_col == "language"
        and detected_cat_col == "category"
        and list(dataset["language"]) == languages
        and list(dataset["category"]) == categories
    ):
        return dataset

    updated = dataset
    if "language" in updated.column_names:
        updated = updated.remove_columns(["language"])
    if "category" in updated.column_names:
        updated = updated.remove_columns(["category"])
    updated = updated.add_column("language", languages)
    updated = updated.add_column("category", categories)
    return updated


def filter_and_sample_by_language_and_category(
    dataset,
    languages=None,
    samples_per_lang_cat=None,
    language_column="language",
    category_column="category",
    seed=42,
    label="indic",
    quota_scale=1.0,
):
    """Filter by configured languages and sample per (language, category) target/waterfill."""
    parsed_languages = parse_languages_spec(languages)
    parsed_samples = parse_samples_per_lang_cat_spec(samples_per_lang_cat)

    raw_langs, raw_cats, detected_lang_col, detected_cat_col = extract_language_and_category(
        dataset,
        language_column=language_column,
        category_column=category_column,
        default_language="unknown",
        default_category="default",
    )

    if parsed_languages is not None:
        if detected_lang_col is None:
            raise ValueError(
                f"[{label}] Language filtering was requested ({parsed_languages}), "
                f"but no language column was found in columns {dataset.column_names}."
            )
        allowed_lower = {lang.lower() for lang in parsed_languages}
        available_langs = sorted(set(raw_langs))
        candidate_indices = [
            idx for idx, lang in enumerate(raw_langs) if lang.lower() in allowed_lower
        ]
        if not candidate_indices:
            raise ValueError(
                f"[{label}] None of the configured languages {parsed_languages} matched "
                f"column '{detected_lang_col}'. Available values: {available_langs[:30]}"
            )
        matched_lower = {raw_langs[idx].lower() for idx in candidate_indices}
        missing = [lang for lang in parsed_languages if lang.lower() not in matched_lower]
        if missing:
            print(
                f"[{label}] Warning: requested language(s) not present in dataset: {missing}. "
                f"Available: {available_langs[:30]}",
                flush=True,
            )
    else:
        candidate_indices = list(range(len(dataset)))

    before_counts = Counter(
        (raw_langs[idx], raw_cats[idx]) for idx in candidate_indices
    )

    if parsed_samples is not None:
        by_lang_cat = defaultdict(lambda: defaultdict(list))
        for idx in candidate_indices:
            by_lang_cat[raw_langs[idx]][raw_cats[idx]].append(idx)

        rng = random.Random(seed)
        selected_indices = []
        for lang in sorted(by_lang_cat.keys()):
            cat_buckets = by_lang_cat[lang]
            cat_counts = {cat: len(idxs) for cat, idxs in cat_buckets.items()}
            lang_entry = _resolve_language_entry(lang, parsed_samples)
            cat_quotas = allocate_language_category_quotas(
                cat_counts, lang_entry, quota_scale=quota_scale
            )
            for cat in sorted(cat_buckets.keys()):
                bucket = list(cat_buckets[cat])
                rng.shuffle(bucket)
                selected_indices.extend(bucket[: cat_quotas.get(cat, len(bucket))])
        selected_indices.sort()
    else:
        selected_indices = candidate_indices

    if not selected_indices:
        raise ValueError(
            f"[{label}] No examples remain after language/category filtering and sampling."
        )

    filtered = _fast_select(dataset, selected_indices)
    filtered = ensure_language_category_columns(
        filtered,
        language_column=detected_lang_col or language_column,
        category_column=detected_cat_col or category_column,
        default_language="unknown",
        default_category="default",
    )

    after_counts = Counter(zip(filtered["language"], filtered["category"]))
    stats = {
        "detected_language_column": detected_lang_col,
        "detected_category_column": detected_cat_col,
        "selected_languages": parsed_languages,
        "before_total": len(dataset),
        "after_language_filter": len(candidate_indices),
        "after_sampling": len(filtered),
        "before_language_category_counts": {
            f"{lang}::{cat}": count for (lang, cat), count in sorted(before_counts.items())
        },
        "after_language_category_counts": {
            f"{lang}::{cat}": count for (lang, cat), count in sorted(after_counts.items())
        },
    }

    if parsed_languages is not None or parsed_samples is not None:
        print(
            f"[{label}] Language/category selection: {len(dataset):,} -> "
            f"{len(candidate_indices):,} (lang filter) -> {len(filtered):,} (per-lang/cat cap)",
            flush=True,
        )
        for (lang, cat), count in sorted(after_counts.items()):
            orig = before_counts[(lang, cat)]
            print(f"  - {lang} / {cat}: {count:,} / {orig:,}", flush=True)

    return filtered, stats
