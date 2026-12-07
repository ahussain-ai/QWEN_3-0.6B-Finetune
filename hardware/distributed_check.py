"""Check prerequisites and runtime state for torch.distributed/FSDP2."""

import os
import torch
import torch.distributed as dist


def main():
    print("Distributed initialized:", dist.is_initialized())
    print("CUDA device count:", torch.cuda.device_count())
    print("NCCL available:", dist.is_nccl_available())
    print("RANK:", os.environ.get("RANK"))
    print("LOCAL_RANK:", os.environ.get("LOCAL_RANK"))
    print("WORLD_SIZE:", os.environ.get("WORLD_SIZE"))

    if torch.cuda.device_count() > 1 and not dist.is_nccl_available():
        raise SystemExit("Multiple CUDA GPUs detected, but NCCL is unavailable.")


if __name__ == "__main__":
    main()
