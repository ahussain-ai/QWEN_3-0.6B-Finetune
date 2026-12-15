"""Compare a fine-tuned model against its base model across Indic and English splits."""

import argparse
import json
from pathlib import Path

from config import (
    ASSISTANT_ONLY_LOSS,
    DATA_DIR,
    ENABLE_THINKING,
    EVAL_BASE_MODEL,
    EVAL_GENERATION_SAMPLES,
    EVAL_MAX_NEW_TOKENS,
    EVAL_OUTPUT_DIR,
    EVAL_SPLITS,
    EVAL_TEMPERATURE,
    EVAL_TOP_P,
    EVAL_TRAINED_MODEL,
    MAX_LENGTH,
    PAD_TO_MULTIPLE_OF,
    PAD_TOKEN_ID,
    PER_DEVICE_EVAL_BATCH_SIZE,
    PRECISION,
    SPLIT_SEED,
)
from evaluation.evaluator import evaluate_model_on_splits

_LOWER_IS_BETTER = ("loss", "perplexity")
_COMPARED_METRICS = (
    "loss",
    "perplexity",
    "token_accuracy",
    "rouge_l_f1",
    "char_4gram_f1",
    "token_f1",
    "exact_match",
    "distinct_3gram",
    "length_ratio",
)


def compute_metric_deltas(base_metrics, trained_metrics):
    """Compute base, trained, absolute delta, and relative percent change per metric."""
    deltas = {}
    for key in _COMPARED_METRICS:
        b_val = base_metrics.get(key)
        t_val = trained_metrics.get(key)
        if b_val is None and t_val is None:
            continue
        delta = (t_val - b_val) if (b_val is not None and t_val is not None) else None
        pct_change = (
            ((t_val - b_val) / b_val) * 100.0
            if (b_val is not None and t_val is not None and b_val != 0)
            else None
        )
        improved = None
        if delta is not None:
            improved = (delta < 0) if key in _LOWER_IS_BETTER else (delta > 0)
        deltas[key] = {
            "base": b_val,
            "trained": t_val,
            "delta": delta,
            "pct_change": pct_change,
            "improved": improved,
        }
    return deltas


def _compare_grouped_section(base_groups, trained_groups):
    all_keys = sorted(set(base_groups.keys()) | set(trained_groups.keys()))
    compared = {}
    for key in all_keys:
        b_entry = base_groups.get(key, {})
        t_entry = trained_groups.get(key, {})
        compared[key] = {
            "base_examples": b_entry.get("num_examples", 0),
            "trained_examples": t_entry.get("num_examples", 0),
            "base_supervised_tokens": b_entry.get("supervised_tokens", 0),
            "trained_supervised_tokens": t_entry.get("supervised_tokens", 0),
            "metrics": compute_metric_deltas(b_entry, t_entry),
        }
    return compared


def build_side_by_side_samples(base_eval, trained_eval):
    """Pair generation records between base and trained models by (split, orig_idx)."""
    base_gens = base_eval.get("generations", {})
    trained_gens = trained_eval.get("generations", {})
    paired = []

    for split_name in trained_eval.get("splits", {}).keys():
        b_map = {rec["orig_idx"]: rec for rec in base_gens.get(split_name, [])}
        for t_rec in trained_gens.get(split_name, []):
            orig_idx = t_rec["orig_idx"]
            b_rec = b_map.get(orig_idx)
            b_metrics = b_rec["metrics"] if b_rec else {}
            t_metrics = t_rec.get("metrics", {})
            paired.append({
                "split": split_name,
                "orig_idx": orig_idx,
                "language": t_rec.get("language", "unknown"),
                "category": t_rec.get("category", "default"),
                "prompt": t_rec.get("prompt_text", ""),
                "reference": t_rec.get("reference", ""),
                "base_prediction": b_rec.get("prediction", "") if b_rec else "",
                "trained_prediction": t_rec.get("prediction", ""),
                "base_metrics": b_metrics,
                "trained_metrics": t_metrics,
                "rouge_l_delta": (
                    t_metrics["rouge_l_f1"] - b_metrics["rouge_l_f1"]
                    if "rouge_l_f1" in t_metrics and "rouge_l_f1" in b_metrics
                    else None
                ),
                "char_4gram_delta": (
                    t_metrics["char_4gram_f1"] - b_metrics["char_4gram_f1"]
                    if "char_4gram_f1" in t_metrics and "char_4gram_f1" in b_metrics
                    else None
                ),
            })
    return paired


def build_comparison_summary(base_eval, trained_eval):
    """Build structured split, language, and category comparisons."""
    base_splits = base_eval.get("splits", {})
    trained_splits = trained_eval.get("splits", {})
    common_splits = [s for s in trained_splits if s in base_splits]

    split_comparisons = {}
    for split_name in common_splits:
        b_split = base_splits[split_name]
        t_split = trained_splits[split_name]
        split_comparisons[split_name] = {
            "base_examples": b_split["overall"].get("num_examples", 0),
            "trained_examples": t_split["overall"].get("num_examples", 0),
            "overall": compute_metric_deltas(b_split["overall"], t_split["overall"]),
            "by_language": _compare_grouped_section(
                b_split.get("by_language", {}), t_split.get("by_language", {})
            ),
            "by_category": _compare_grouped_section(
                b_split.get("by_category", {}), t_split.get("by_category", {})
            ),
            "by_language_category": _compare_grouped_section(
                b_split.get("by_language_category", {}),
                t_split.get("by_language_category", {}),
            ),
        }

    return {
        "base_model": base_eval.get("model_path"),
        "trained_model": trained_eval.get("model_path"),
        "data_dir": trained_eval.get("data_dir"),
        "max_length": trained_eval.get("max_length"),
        "enable_thinking": trained_eval.get("enable_thinking"),
        "assistant_only_loss": trained_eval.get("assistant_only_loss"),
        "splits": split_comparisons,
    }


def _fmt(val, fmt_spec):
    if val is None:
        return "n/a"
    return format(val, fmt_spec)


def _fmt_delta(delta, fmt_spec, pct=None):
    if delta is None:
        return "n/a"
    sign = "+" if delta > 0 else ""
    out = f"{sign}{format(delta, fmt_spec)}"
    if pct is not None:
        p_sign = "+" if pct > 0 else ""
        out += f" ({p_sign}{pct:.1f}%)"
    return out


def format_markdown_report(comparison):
    """Render a concise Markdown comparison report."""
    lines = [
        "# Base vs. Fine-Tuned Model Evaluation Report",
        "",
        f"- **Base model**: `{comparison['base_model']}`",
        f"- **Trained model**: `{comparison['trained_model']}`",
        f"- **Dataset**: `{comparison['data_dir']}`",
        f"- **Max length**: `{comparison['max_length']}` | "
        f"**Assistant-only loss**: `{comparison['assistant_only_loss']}` | "
        f"**Thinking**: `{comparison['enable_thinking']}`",
        "",
    ]

    for split_name, split_data in comparison.get("splits", {}).items():
        overall = split_data.get("overall", {})
        lines.extend([
            f"## Split: `{split_name}` (n={split_data.get('trained_examples', 0):,})",
            "",
            "| Metric | Base | Trained | Delta |",
            "| :--- | :---: | :---: | :---: |",
        ])
        for metric, spec in (
            ("loss", ".4f"),
            ("perplexity", ".3f"),
            ("token_accuracy", ".2%"),
            ("rouge_l_f1", ".4f"),
            ("char_4gram_f1", ".4f"),
            ("token_f1", ".4f"),
            ("distinct_3gram", ".4f"),
        ):
            if metric not in overall:
                continue
            item = overall[metric]
            pct = item.get("pct_change") if metric in _LOWER_IS_BETTER else None
            lines.append(
                f"| `{metric}` | {_fmt(item['base'], spec)} | "
                f"{_fmt(item['trained'], spec)} | {_fmt_delta(item['delta'], spec, pct)} |"
            )
        lines.append("")

        by_lang = split_data.get("by_language", {})
        if len(by_lang) > 1 or (len(by_lang) == 1 and "unknown" not in by_lang):
            lines.extend([
                f"### `{split_name}` by Language",
                "",
                "| Language | N | Base Loss | Trained Loss | Delta Loss | Base PPL | Trained PPL | Trained chrF4 |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ])
            for lang, entry in by_lang.items():
                m = entry["metrics"]
                loss_item = m.get("loss", {})
                ppl_item = m.get("perplexity", {})
                chrf_item = m.get("char_4gram_f1", {})
                lines.append(
                    f"| `{lang}` | {entry['trained_examples']:,} | "
                    f"{_fmt(loss_item.get('base'), '.4f')} | "
                    f"{_fmt(loss_item.get('trained'), '.4f')} | "
                    f"{_fmt_delta(loss_item.get('delta'), '.4f', loss_item.get('pct_change'))} | "
                    f"{_fmt(ppl_item.get('base'), '.3f')} | "
                    f"{_fmt(ppl_item.get('trained'), '.3f')} | "
                    f"{_fmt(chrf_item.get('trained'), '.4f')} |"
                )
            lines.append("")

        by_cat = split_data.get("by_category", {})
        if len(by_cat) > 1 or (len(by_cat) == 1 and "default" not in by_cat):
            lines.extend([
                f"### `{split_name}` by Category",
                "",
                "| Category | N | Base Loss | Trained Loss | Delta Loss | Base PPL | Trained PPL | Trained chrF4 |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ])
            for cat, entry in by_cat.items():
                m = entry["metrics"]
                loss_item = m.get("loss", {})
                ppl_item = m.get("perplexity", {})
                chrf_item = m.get("char_4gram_f1", {})
                lines.append(
                    f"| `{cat}` | {entry['trained_examples']:,} | "
                    f"{_fmt(loss_item.get('base'), '.4f')} | "
                    f"{_fmt(loss_item.get('trained'), '.4f')} | "
                    f"{_fmt_delta(loss_item.get('delta'), '.4f', loss_item.get('pct_change'))} | "
                    f"{_fmt(ppl_item.get('base'), '.3f')} | "
                    f"{_fmt(ppl_item.get('trained'), '.3f')} | "
                    f"{_fmt(chrf_item.get('trained'), '.4f')} |"
                )
            lines.append("")

    return "\n".join(lines)


def _strip_generations_for_summary(eval_result):
    return {k: v for k, v in eval_result.items() if k != "generations"}


def compare_models(
    base_model=EVAL_BASE_MODEL,
    trained_model=EVAL_TRAINED_MODEL,
    data_dir=DATA_DIR,
    output_dir=EVAL_OUTPUT_DIR,
    splits=EVAL_SPLITS,
    base_results_path=None,
    trained_only=False,
    max_samples_per_split=0,
    generation_samples=EVAL_GENERATION_SAMPLES,
    max_new_tokens=EVAL_MAX_NEW_TOKENS,
    temperature=EVAL_TEMPERATURE,
    top_p=EVAL_TOP_P,
    batch_size=PER_DEVICE_EVAL_BATCH_SIZE,
    precision=PRECISION,
    enable_thinking=ENABLE_THINKING,
    assistant_only_loss=ASSISTANT_ONLY_LOSS,
    max_length=MAX_LENGTH,
    pad_token_id=PAD_TOKEN_ID,
    pad_to_multiple_of=PAD_TO_MULTIPLE_OF,
    seed=SPLIT_SEED,
):
    """Evaluate the trained model and (unless trained_only=True) compare against base model."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    common_kwargs = {
        "data_dir": data_dir,
        "splits": tuple(splits),
        "max_length": max_length,
        "enable_thinking": enable_thinking,
        "assistant_only_loss": assistant_only_loss,
        "max_samples_per_split": max_samples_per_split,
        "generation_samples": generation_samples,
        "max_new_tokens": max_new_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "batch_size": batch_size,
        "precision": precision,
        "pad_token_id": pad_token_id,
        "pad_to_multiple_of": pad_to_multiple_of,
        "seed": seed,
    }

    trained_eval = evaluate_model_on_splits(
        model_path=trained_model,
        model_label="trained",
        **common_kwargs,
    )
    (out_path / "trained_results.json").write_text(
        json.dumps(_strip_generations_for_summary(trained_eval), indent=2),
        encoding="utf-8",
    )

    if trained_only:
        print(f"\nSaved trained-only evaluation to: {out_path.resolve()}", flush=True)
        return {"trained_eval": trained_eval, "comparison": None}

    if base_results_path and Path(base_results_path).is_file():
        print(
            f"\nLoading cached base model evaluation from '{base_results_path}'...",
            flush=True,
        )
        base_eval = json.loads(Path(base_results_path).read_text(encoding="utf-8"))
    else:
        base_eval = evaluate_model_on_splits(
            model_path=base_model,
            model_label="base",
            **common_kwargs,
        )
        (out_path / "base_results.json").write_text(
            json.dumps(base_eval, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    comparison = build_comparison_summary(base_eval, trained_eval)
    report_md = format_markdown_report(comparison)
    side_by_side = build_side_by_side_samples(base_eval, trained_eval)

    (out_path / "comparison_summary.json").write_text(
        json.dumps(comparison, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (out_path / "comparison_report.md").write_text(report_md, encoding="utf-8")
    with open(out_path / "side_by_side_samples.jsonl", "w", encoding="utf-8") as fh:
        for row in side_by_side:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    print("\n" + "=" * 72)
    print("BASE VS. TRAINED COMPARISON SUMMARY")
    print("=" * 72)
    print(report_md)
    print(f"Artifacts saved to: {out_path.resolve()}", flush=True)

    return {
        "base_eval": base_eval,
        "trained_eval": trained_eval,
        "comparison": comparison,
        "side_by_side": side_by_side,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate trained model and compare against the base model."
    )
    parser.add_argument("--base-model", default=EVAL_BASE_MODEL)
    parser.add_argument("--trained-model", default=EVAL_TRAINED_MODEL)
    parser.add_argument("--data-dir", default=DATA_DIR)
    parser.add_argument("--output-dir", default=EVAL_OUTPUT_DIR)
    parser.add_argument(
        "--splits",
        default=",".join(EVAL_SPLITS),
        help="Comma-separated dataset splits to evaluate (default: test,test_english)",
    )
    parser.add_argument(
        "--base-results",
        default=None,
        help="Optional path to a cached base_results.json to skip re-evaluating base model.",
    )
    parser.add_argument(
        "--trained-only",
        action="store_true",
        help="Evaluate only the trained model without comparing against the base model.",
    )
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--generation-samples", type=int, default=EVAL_GENERATION_SAMPLES)
    parser.add_argument("--max-new-tokens", type=int, default=EVAL_MAX_NEW_TOKENS)
    parser.add_argument("--temperature", type=float, default=EVAL_TEMPERATURE)
    parser.add_argument("--top-p", type=float, default=EVAL_TOP_P)
    parser.add_argument("--batch-size", type=int, default=PER_DEVICE_EVAL_BATCH_SIZE)
    parser.add_argument("--precision", default=PRECISION)
    parser.add_argument("--max-length", type=int, default=MAX_LENGTH)
    parser.add_argument("--seed", type=int, default=SPLIT_SEED)
    args = parser.parse_args()

    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    compare_models(
        base_model=args.base_model,
        trained_model=args.trained_model,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        splits=splits,
        base_results_path=args.base_results,
        trained_only=args.trained_only,
        max_samples_per_split=args.max_samples,
        generation_samples=args.generation_samples,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        batch_size=args.batch_size,
        precision=args.precision,
        max_length=args.max_length,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
