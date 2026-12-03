"""
Phase 3 - Evaluate base vs fine-tuned, head-to-head, on the SAME data with the
SAME prompt and SAME scoring. This is what turns "different" into "better".

For each model we compute:
  - overall exact-match intent accuracy
  - per-intent accuracy breakdown
  - every prediction (saved) so you can inspect failures
And head-to-head:
  - improvements  (base wrong -> fine-tuned right)
  - regressions   (base right -> fine-tuned wrong)

Run on Colab (GPU) AFTER training, e.g.:
    python src/evaluate.py --adapter results/adapter/baseline --split test
    python src/evaluate.py --adapter results/adapter/baseline --split benchmark
"""
import argparse
import gc
import json
import os
from collections import defaultdict

# Plain, reliable downloads (fast-download has written 0-byte files on Colab).
# Must be set BEFORE importing unsloth.
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
os.environ["HF_HUB_DISABLE_XET"] = "1"

import torch
from unsloth import FastLanguageModel

from utils import load_config, load_jsonl, normalize_label, to_chat_messages


def load_model(spec, cfg, base_override=None):
    """spec == 'base' loads the untuned base model; otherwise an adapter dir."""
    base = base_override or cfg["model"]["base_model"]
    name = base if spec == "base" else spec
    model, tok = FastLanguageModel.from_pretrained(
        model_name=name,
        max_seq_length=cfg["model"]["max_seq_length"],
        load_in_4bit=cfg["model"]["load_in_4bit"],
        dtype=None,
    )
    FastLanguageModel.for_inference(model)  # 2x faster inference
    return model, tok


def free(model):
    del model
    gc.collect()
    torch.cuda.empty_cache()


@torch.no_grad()
def generate_label(model, tok, record, max_new_tokens=16):
    inputs = tok.apply_chat_template(
        to_chat_messages(record, include_answer=False),
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
    ).to(model.device)
    out = model.generate(
        input_ids=inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,                 # greedy => deterministic, reproducible
        pad_token_id=tok.eos_token_id,
    )
    gen = out[0][inputs.shape[1]:]
    return tok.decode(gen, skip_special_tokens=True)


def evaluate_model(model, tok, rows, label_space):
    preds = []
    correct = 0
    for i, r in enumerate(rows):
        raw = generate_label(model, tok, r)
        pred = normalize_label(raw, label_space)
        ok = int(pred == r["output"])
        correct += ok
        preds.append({"input": r["input"], "gold": r["output"],
                      "raw": raw.strip(), "pred": pred, "correct": bool(ok)})
        if (i + 1) % 25 == 0:
            print(f"  {i + 1}/{len(rows)} scored", flush=True)
    return correct / len(rows), preds


def per_intent_accuracy(preds):
    tot = defaultdict(int)
    hit = defaultdict(int)
    for p in preds:
        tot[p["gold"]] += 1
        hit[p["gold"]] += p["correct"]
    return {g: {"acc": hit[g] / tot[g], "n": tot[g]} for g in sorted(tot)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/train_config.yaml")
    ap.add_argument("--base_model", default=None, help="override base model (e.g. a local folder)")
    ap.add_argument("--adapter", required=True, help="path to adapter dir, or 'base' for base-only")
    ap.add_argument("--split", default="test", choices=["test", "benchmark", "val"])
    args = ap.parse_args()

    cfg = load_config(args.config)
    pdir = cfg["data"]["processed_dir"]
    rows = load_jsonl(os.path.join(pdir, f"{args.split}.jsonl"))
    label_space = json.load(open(os.path.join(pdir, "label_space.json"), encoding="utf-8"))
    print(f"Evaluating on '{args.split}' split: {len(rows)} examples\n")

    # ----- base model -----
    print("== BASE model ==")
    bmodel, btok = load_model("base", cfg, base_override=args.base_model)
    base_acc, base_preds = evaluate_model(bmodel, btok, rows, label_space)
    free(bmodel)
    print(f"BASE accuracy: {base_acc:.3f}\n")

    # ----- fine-tuned model -----
    print(f"== FINE-TUNED model ({args.adapter}) ==")
    fmodel, ftok = load_model(args.adapter, cfg)
    ft_acc, ft_preds = evaluate_model(fmodel, ftok, rows, label_space)
    free(fmodel)
    print(f"FINE-TUNED accuracy: {ft_acc:.3f}\n")

    # ----- head-to-head -----
    improvements, regressions = [], []
    for b, f in zip(base_preds, ft_preds):
        if not b["correct"] and f["correct"]:
            improvements.append({"input": b["input"], "gold": b["gold"],
                                 "base_pred": b["pred"], "ft_pred": f["pred"]})
        elif b["correct"] and not f["correct"]:
            regressions.append({"input": b["input"], "gold": b["gold"],
                                "base_pred": b["pred"], "ft_pred": f["pred"]})

    result = {
        "split": args.split,
        "adapter": args.adapter,
        "base_model": cfg["model"]["base_model"],
        "n_examples": len(rows),
        "base_accuracy": round(base_acc, 4),
        "finetuned_accuracy": round(ft_acc, 4),
        "absolute_improvement": round(ft_acc - base_acc, 4),
        "n_improvements": len(improvements),
        "n_regressions": len(regressions),
        "improvements": improvements,
        "regressions": regressions,
        "base_per_intent": per_intent_accuracy(base_preds),
        "finetuned_per_intent": per_intent_accuracy(ft_preds),
        "base_predictions": base_preds,
        "finetuned_predictions": ft_preds,
    }

    os.makedirs("results/eval", exist_ok=True)
    tag = os.path.basename(args.adapter.rstrip("/\\")) if args.adapter != "base" else "base"
    out_path = f"results/eval/{tag}_{args.split}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    # ----- summary -----
    print("=" * 52)
    print(f"  SPLIT:      {args.split}  ({len(rows)} examples)")
    print(f"  BASE:       {base_acc:6.1%}")
    print(f"  FINE-TUNED: {ft_acc:6.1%}")
    print(f"  IMPROVEMENT:{ft_acc - base_acc:+6.1%}")
    print(f"  fixed (base X -> ft OK): {len(improvements)}")
    print(f"  regressions (base OK -> ft X): {len(regressions)}")
    print("=" * 52)
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
