"""
Phase 2 - QLoRA fine-tuning with Unsloth + TRL, tracked in MLflow.

Runs on a free Colab T4. Fully driven by config/train_config.yaml, with CLI
overrides so the SAME script powers the hyperparameter sweep.

Features:
  - 4-bit QLoRA (memory-efficient).
  - LoRA on attention + MLP projections.
  - Validation every N steps, early stopping, best-checkpoint selection.
  - MLflow logging of params, loss curves, and val metrics.
  - Saves ONLY the LoRA adapter (tiny) for deployment.

Example (single run):
    python src/train.py --config config/train_config.yaml --run_name baseline

Example (one sweep point):
    python src/train.py --config config/train_config.yaml \
        --lora_r 32 --lr 1e-4 --epochs 5 --run_name r32_lr1e4_e5
"""
import argparse
import os

# Use plain, reliable downloads. Unsloth's "fast download" (hf_transfer/Xet) has
# been writing 0-byte tokenizer.json files on Colab, which then crash loading.
# These must be set BEFORE importing unsloth.
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
os.environ["HF_HUB_DISABLE_XET"] = "1"

# Unsloth must be imported before transformers/trl for its patches to apply.
from unsloth import FastLanguageModel, is_bfloat16_supported

import mlflow
from datasets import Dataset
from transformers import EarlyStoppingCallback
from trl import SFTConfig, SFTTrainer

from utils import load_config, load_jsonl, to_chat_messages


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/train_config.yaml")
    ap.add_argument("--base_model", default=None, help="override base model (e.g. a local folder)")
    # sweep overrides (fall back to config when omitted)
    ap.add_argument("--lora_r", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--run_name", default="baseline")
    ap.add_argument("--output_dir", default=None)
    return ap.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)

    seed = cfg["seed"]
    mcfg, lcfg, tcfg = cfg["model"], cfg["lora"], cfg["training"]

    # resolve effective hyperparameters (CLI overrides config)
    lora_r = args.lora_r if args.lora_r is not None else lcfg["r"]
    lora_alpha = 2 * lora_r  # keep the 2x-rank heuristic even when sweeping r
    lr = args.lr if args.lr is not None else tcfg["learning_rate"]
    epochs = args.epochs if args.epochs is not None else tcfg["num_epochs"]
    output_dir = args.output_dir or os.path.join(tcfg["output_dir"], args.run_name)

    # ---------------- MLflow ----------------
    # New MLflow refuses the file store unless this opt-in is set. We keep the
    # file store (not sqlite) because Drive's FUSE mount breaks SQLite locking.
    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    # MLFLOW_TRACKING_URI (e.g. a Drive folder) is set by the Colab notebook.
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "file:./mlruns"))
    mlflow.set_experiment(cfg["project_name"])

    # ---------------- Model (4-bit QLoRA) ----------------
    base_model = args.base_model or mcfg["base_model"]
    print(f"Loading {base_model} in 4-bit ...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=base_model,
        max_seq_length=mcfg["max_seq_length"],
        load_in_4bit=mcfg["load_in_4bit"],
        dtype=None,  # auto: bf16 if supported else fp16
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lcfg["dropout"],
        target_modules=lcfg["target_modules"],
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=seed,
    )

    # ---------------- Data ----------------
    pdir = cfg["data"]["processed_dir"]

    def make_ds(split):
        rows = load_jsonl(os.path.join(pdir, f"{split}.jsonl"))
        texts = [
            tokenizer.apply_chat_template(
                to_chat_messages(r, include_answer=True),
                tokenize=False,
                add_generation_prompt=False,
            )
            for r in rows
        ]
        return Dataset.from_dict({"text": texts})

    train_ds, val_ds = make_ds("train"), make_ds("val")
    print(f"train={len(train_ds)}  val={len(val_ds)}")

    # ---------------- Trainer ----------------
    sft_cfg = SFTConfig(
        dataset_text_field="text",
        max_seq_length=mcfg["max_seq_length"],
        per_device_train_batch_size=tcfg["per_device_batch_size"],
        per_device_eval_batch_size=tcfg["per_device_batch_size"],
        gradient_accumulation_steps=tcfg["grad_accum_steps"],
        warmup_ratio=tcfg["warmup_ratio"],
        num_train_epochs=epochs,
        learning_rate=lr,
        weight_decay=tcfg["weight_decay"],
        lr_scheduler_type=tcfg["lr_scheduler"],
        logging_steps=tcfg["logging_steps"],
        eval_strategy="steps",
        eval_steps=tcfg["eval_steps"],
        save_strategy="steps",
        save_steps=tcfg["save_steps"],
        save_total_limit=2,
        load_best_model_at_end=True,       # restore best val checkpoint
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        fp16=not is_bfloat16_supported(),
        bf16=is_bfloat16_supported(),
        optim="adamw_8bit",
        seed=seed,
        output_dir=output_dir,
        report_to="mlflow",
        run_name=args.run_name,
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        args=sft_cfg,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=tcfg["early_stopping_patience"])],
    )

    # Train ONLY on the assistant's answer (mask the long shared prompt).
    # Degrades gracefully if the TRL/Unsloth helper isn't available.
    try:
        from unsloth.chat_templates import train_on_responses_only
        trainer = train_on_responses_only(
            trainer,
            instruction_part="<|im_start|>user\n",
            response_part="<|im_start|>assistant\n",
        )
        print("Training on responses only (prompt masked).")
    except Exception as e:  # noqa: BLE001
        print(f"[warn] response-only masking unavailable, training on full text: {e}")

    with mlflow.start_run(run_name=args.run_name):
        mlflow.log_params({
            "base_model": base_model,
            "lora_r": lora_r,
            "lora_alpha": lora_alpha,
            "lora_dropout": lcfg["dropout"],
            "learning_rate": lr,
            "epochs": epochs,
            "eff_batch_size": tcfg["per_device_batch_size"] * tcfg["grad_accum_steps"],
            "max_seq_length": mcfg["max_seq_length"],
        })
        stats = trainer.train()
        mlflow.log_metric("train_runtime_sec", stats.metrics.get("train_runtime", 0.0))

        # Save ONLY the adapter (tiny, <100MB) + tokenizer.
        model.save_pretrained(output_dir)
        tokenizer.save_pretrained(output_dir)
        print(f"\nAdapter saved to: {output_dir}")

    print("Phase 2 training complete.")


if __name__ == "__main__":
    main()
