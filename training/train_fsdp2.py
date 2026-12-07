"""Run the existing FSDP2 training path under torchrun."""

import os
from training.engine import run_training


def main():
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size < 2:
        raise RuntimeError(
            "Launch this module with torchrun and at least two GPUs. "
            "Use training.dispatch for automatic selection."
        )
    run_training(distributed=True)


if __name__ == "__main__":
    main()
