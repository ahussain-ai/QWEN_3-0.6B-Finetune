"""Standalone model evaluation and base-vs-trained comparison package."""


def __getattr__(name):
    if name == "compare_models":
        from evaluation.compare import compare_models
        return compare_models
    if name == "evaluate_model_on_splits":
        from evaluation.evaluator import evaluate_model_on_splits
        return evaluate_model_on_splits
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["compare_models", "evaluate_model_on_splits"]
