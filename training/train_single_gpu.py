"""Run the training configuration on one CUDA GPU."""

from training.engine import run_training


def main():
    run_training(distributed=False)


if __name__ == "__main__":
    main()
