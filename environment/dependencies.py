"""Check runtime dependencies without assuming a Kaggle environment."""

import importlib
import sys

REQUIRED_MODULES = (
    "torch",
    "transformers",
    "datasets",
    "accelerate",
    "pyarrow",
    "numpy",
    "pandas",
    "tqdm",
)
OPTIONAL_MODULES = ("google.cloud.bigquery_storage",)


def check_modules():
    failed = []
    for module_name in REQUIRED_MODULES:
        try:
            module = importlib.import_module(module_name)
            print(f"[OK] {module_name}: {getattr(module, '__version__', 'installed')}")
        except Exception as exc:
            failed.append(module_name)
            print(f"[MISSING] {module_name}: {exc}")

    for module_name in OPTIONAL_MODULES:
        try:
            importlib.import_module(module_name)
            print(f"[OK - optional] {module_name}")
        except Exception:
            print(f"[OPTIONAL - not installed] {module_name}")

    if failed:
        raise SystemExit(
            "Missing required dependencies: " + ", ".join(failed)
        )
    print("Dependency check passed.")


if __name__ == "__main__":
    check_modules()
