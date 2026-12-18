
import os
import subprocess
import modal

APP_NAME = "qwen3-indic-training"

REPO = "https://github.com/ahussain-ai/QWEN_3-0.6B-Finetune.git"
REPO_DIR = "/opt/qwen"
VOL_DIR = "/vol"

DATASET_REPO = "shivamchat360/IndicAlignMini"
MODEL = "Qwen/Qwen3-1.7B"

app = modal.App(APP_NAME)

volume = modal.Volume.from_name(
    "qwen3-indic-storage",
    create_if_missing=True,
)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .run_commands(
        f"git clone {REPO} {REPO_DIR}",
        f"cd {REPO_DIR} && pip install --upgrade pip && pip install -r requirements.txt",
    )
)

@app.function(
    image=image,
    gpu="L40S",
    cpu=4,
    memory=32768,
    timeout=36000,
    volumes={VOL_DIR: volume},
    secrets=[modal.Secret.from_name("hf-token")],
)
def train():

    env = os.environ.copy()

    env.update({
        "HF_HOME": f"{VOL_DIR}/hf-cache",
        "HF_HUB_CACHE": f"{VOL_DIR}/hf-cache/hub",
        "HF_DATASETS_CACHE": f"{VOL_DIR}/hf-cache/datasets",

        "QWEN_PRECISION": "bf16",
        "QWEN_GRADIENT_CHECKPOINTING": "true",
        "QWEN_ENABLE_THINKING": "false",

        "QWEN_EARLY_STOPPING_PATIENCE": "0",
        "QWEN_LOAD_BEST_MODEL_AT_END": "false",
        "QWEN_SAVE_TOTAL_LIMIT": "2",

        "QWEN_DATA_DIR": f"{VOL_DIR}/data/indic-align",
        "QWEN_OUTPUT_DIR": f"{VOL_DIR}/checkpoints",
        "QWEN_FINAL_DIR": f"{VOL_DIR}/final",
        "QWEN_EVAL_OUTPUT_DIR": f"{VOL_DIR}/evaluation",
    })

    command = [
        "bash", "run_pipeline.sh",

        "--pull-from-hub", DATASET_REPO,
        "--model", MODEL,

        "--data-dir", f"{VOL_DIR}/data/indic-align",
        "--ckpt-dir", f"{VOL_DIR}/checkpoints",
        "--final-dir", f"{VOL_DIR}/final",
        "--eval-dir", f"{VOL_DIR}/evaluation",

        "--max-length", "8192",
        "--epochs", "1",

        "--batch-size", "1",
        "--eval-batch-size", "1",
        "--grad-accum", "1",

        "--eval-steps", "1000",
        "--save-steps", "100",
        "--eval-max-samples", "128",

        "--skip-eval",
    ]

    try:
        print("Starting Qwen3-1.7B training on Modal L40S")
        subprocess.run(
            command,
            cwd=REPO_DIR,
            env=env,
            check=True,
        )
    finally:
        volume.commit()

@app.local_entrypoint()
def main():
    train.remote()
