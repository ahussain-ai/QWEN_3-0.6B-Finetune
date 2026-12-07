"""Inspect Python, CUDA, GPU, and distributed runtime availability."""

import platform
import sys


def main():
    print("Python:", sys.version)
    print("Platform:", platform.platform())

    try:
        import torch
    except ImportError as exc:
        raise SystemExit("PyTorch is not installed.") from exc

    print("PyTorch:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())
    print("CUDA runtime:", torch.version.cuda)
    print("GPU count:", torch.cuda.device_count())
    print("NCCL available:", torch.distributed.is_nccl_available())

    for index in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(index)
        print(
            f"GPU {index}: {props.name} | "
            f"{props.total_memory / 1024**3:.2f} GiB | "
            f"compute capability {props.major}.{props.minor}"
        )


if __name__ == "__main__":
    main()
