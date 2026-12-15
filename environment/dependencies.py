"""Check runtime dependencies without assuming a Kaggle environment."""

import importlib

REQUIRED_MODULES = (
    "torch",
    "transformers",
    "datasets",
    "accelerate",
    "trl",
    "pyarrow",
    "numpy",
    "pandas",
    "tqdm",
)


def check_modules():
    failed = []
    for module_name in REQUIRED_MODULES:
        try:
            module = importlib.import_module(module_name)
            print(f"[OK] {module_name}: {getattr(module, '__version__', 'installed')}")
        except Exception as exc:
            failed.append(module_name)
            print(f"[MISSING] {module_name}: {exc}")

    if failed:
        raise SystemExit(
            "Missing required dependencies: " + ", ".join(failed)
        )
    print("Dependency check passed.")


if __name__ == "__main__":
    check_modules()
