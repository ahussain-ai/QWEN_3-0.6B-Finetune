"""Automatically select single-GPU or multi-GPU FSDP2 training."""

import argparse
import subprocess
import sys
import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--nproc-per-node", type=int, default=None,
                        help="Override detected GPU count (advanced use).")
    args = parser.parse_args()

    detected_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    gpu_count = args.nproc_per_node if args.nproc_per_node is not None else detected_gpus

    if gpu_count < 1:
        raise SystemExit("No CUDA GPU detected. Training requires CUDA.")

    if gpu_count == 1:
        print("Detected one GPU: selecting single-GPU training.", flush=True)
        command = [sys.executable, "-m", "training.train_single_gpu"]
    else:
        print(f"Detected {gpu_count} GPUs: selecting distributed FSDP2 training.", flush=True)
        command = [
            sys.executable, "-m", "torch.distributed.run",
            "--standalone", "--nnodes=1",
            f"--nproc_per_node={gpu_count}",
            "-m", "training.train_fsdp2",
        ]

    raise SystemExit(subprocess.call(command))


if __name__ == "__main__":
    main()
