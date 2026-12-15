"""Evaluation metrics for assistant-only loss, perplexity, and text generation."""

from collections import Counter, defaultdict
import math
import re

import torch

_THINK_BLOCK_RE = re.compile(r"^\s*<think>.*?</think>\s*", re.DOTALL)


def compute_perplexity(avg_loss):
    """Compute perplexity exp(loss) safely, returning None on invalid values."""
    if avg_loss is None or not math.isfinite(avg_loss):
        return None
    return math.exp(min(float(avg_loss), 100.0))


def compute_token_accuracy_counts(logits, labels):
    """Return (correct_predictions, supervised_token_count) for shifted next-token labels."""
    shift_logits = logits[:, :-1, :]
    shift_labels = labels[:, 1:]
    mask = shift_labels != -100
    total = int(mask.sum().item())
    if total == 0:
        return 0, 0
    preds = shift_logits.argmax(dim=-1)
    correct = int(((preds == shift_labels) & mask).sum().item())
    return correct, total


def strip_thinking_block(text):
    """Remove leading Qwen3 <think>...</think> block if present."""
    if not text:
        return ""
    return _THINK_BLOCK_RE.sub("", str(text)).strip()


def _normalize_tokens(text):
    return " ".join(str(text or "").strip().lower().split()).split()


def compute_exact_match(prediction, reference):
    """Normalized exact string match (1.0 or 0.0)."""
    pred_norm = " ".join(str(prediction or "").strip().lower().split())
    ref_norm = " ".join(str(reference or "").strip().lower().split())
    if not ref_norm and not pred_norm:
        return 1.0
    return 1.0 if pred_norm == ref_norm else 0.0


def compute_token_f1(prediction, reference):
    """Multiset unigram token F1 over whitespace-normalized Unicode tokens."""
    pred_tokens = _normalize_tokens(prediction)
    ref_tokens = _normalize_tokens(reference)
    if not pred_tokens and not ref_tokens:
        return 1.0
    if not pred_tokens or not ref_tokens:
        return 0.0
    common = sum((Counter(pred_tokens) & Counter(ref_tokens)).values())
    if common == 0:
        return 0.0
    precision = common / len(pred_tokens)
    recall = common / len(ref_tokens)
    return 2.0 * precision * recall / (precision + recall)


def compute_rouge_l_f1(prediction, reference, max_tokens=512):
    """LCS-based ROUGE-L F1 over whitespace-normalized Unicode tokens."""
    pred_tokens = _normalize_tokens(prediction)[:max_tokens]
    ref_tokens = _normalize_tokens(reference)[:max_tokens]
    if not pred_tokens and not ref_tokens:
        return 1.0
    if not pred_tokens or not ref_tokens:
        return 0.0

    # Space-efficient DP keeping only two rows.
    if len(pred_tokens) < len(ref_tokens):
        short_toks, long_toks = pred_tokens, ref_tokens
    else:
        short_toks, long_toks = ref_tokens, pred_tokens

    prev = [0] * (len(short_toks) + 1)
    for tok_l in long_toks:
        curr = [0] * (len(short_toks) + 1)
        for j, tok_s in enumerate(short_toks, start=1):
            if tok_l == tok_s:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = prev[j] if prev[j] >= curr[j - 1] else curr[j - 1]
        prev = curr

    lcs = prev[-1]
    if lcs == 0:
        return 0.0
    precision = lcs / len(pred_tokens)
    recall = lcs / len(ref_tokens)
    return 2.0 * precision * recall / (precision + recall)


def compute_char_ngram_f1(prediction, reference, n=4):
    """Character n-gram F1 (chrF-style), robust for morphologically rich Indic scripts."""
    pred_str = " ".join(str(prediction or "").strip().split())
    ref_str = " ".join(str(reference or "").strip().split())
    if not pred_str and not ref_str:
        return 1.0
    if not pred_str or not ref_str:
        return 0.0

    eff_n = min(n, max(1, min(len(pred_str), len(ref_str))))
    pred_grams = Counter(pred_str[i : i + eff_n] for i in range(len(pred_str) - eff_n + 1))
    ref_grams = Counter(ref_str[i : i + eff_n] for i in range(len(ref_str) - eff_n + 1))
    common = sum((pred_grams & ref_grams).values())
    if common == 0:
        return 0.0
    precision = common / sum(pred_grams.values())
    recall = common / sum(ref_grams.values())
    return 2.0 * precision * recall / (precision + recall)


def compute_distinct_ngram_ratio(text, n=3):
    """Return unique/total n-gram ratio (lower values indicate repetitive loops)."""
    tokens = _normalize_tokens(text)
    if len(tokens) < n:
        return 1.0 if tokens else 0.0
    grams = [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]
    return len(set(grams)) / len(grams)


def compute_generation_pair_metrics(prediction, reference):
    """Compute reference-based and surface quality metrics for one prediction/reference pair."""
    pred_text = str(prediction or "").strip()
    ref_text = str(reference or "").strip()
    pred_chars = len(pred_text)
    ref_chars = len(ref_text)
    return {
        "rouge_l_f1": compute_rouge_l_f1(pred_text, ref_text),
        "token_f1": compute_token_f1(pred_text, ref_text),
        "char_4gram_f1": compute_char_ngram_f1(pred_text, ref_text, n=4),
        "exact_match": compute_exact_match(pred_text, ref_text),
        "length_ratio": (pred_chars / ref_chars) if ref_chars > 0 else 0.0,
        "distinct_3gram": compute_distinct_ngram_ratio(pred_text, n=3),
        "pred_chars": pred_chars,
        "ref_chars": ref_chars,
    }


def aggregate_loss_records(records):
    """Aggregate token-weighted NLL loss, perplexity, and token accuracy over records."""
    if not records:
        return {
            "num_examples": 0,
            "supervised_tokens": 0,
            "loss": None,
            "perplexity": None,
            "token_accuracy": None,
        }
    total_nll = sum(r["nll_sum"] for r in records)
    total_tokens = sum(r["supervised_tokens"] for r in records)
    total_correct = sum(r["correct_tokens"] for r in records)
    avg_loss = (total_nll / total_tokens) if total_tokens > 0 else None
    return {
        "num_examples": len(records),
        "supervised_tokens": int(total_tokens),
        "loss": avg_loss,
        "perplexity": compute_perplexity(avg_loss),
        "token_accuracy": (total_correct / total_tokens) if total_tokens > 0 else None,
    }


def aggregate_generation_records(records):
    """Aggregate mean generation metrics over generation records."""
    if not records:
        return {"num_generations": 0}
    metric_keys = (
        "rouge_l_f1",
        "token_f1",
        "char_4gram_f1",
        "exact_match",
        "length_ratio",
        "distinct_3gram",
        "pred_chars",
        "ref_chars",
    )
    summary = {"num_generations": len(records)}
    for key in metric_keys:
        vals = [r["metrics"][key] for r in records if key in r.get("metrics", {})]
        if vals:
            summary[key] = sum(vals) / len(vals)
    return summary


def aggregate_grouped_metrics(loss_records, gen_records, key_fn):
    """Aggregate loss + generation metrics grouped by key_fn(record)."""
    loss_groups = defaultdict(list)
    for rec in loss_records:
        loss_groups[key_fn(rec)].append(rec)

    gen_groups = defaultdict(list)
    for rec in gen_records:
        gen_groups[key_fn(rec)].append(rec)

    all_keys = sorted(set(loss_groups.keys()) | set(gen_groups.keys()))
    grouped = {}
    for key in all_keys:
        entry = aggregate_loss_records(loss_groups.get(key, []))
        gen_summary = aggregate_generation_records(gen_groups.get(key, []))
        entry.update(gen_summary)
        grouped[key] = entry
    return grouped
