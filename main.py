"""Top-level entry point for single-GPU fine-tuning."""

from training.engine import run_training


def main():
    run_training()


if __name__ == "__main__":
    main()
