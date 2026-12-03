"""
Phase 3 - Catastrophic forgetting check.

Fine-tuning hard on one narrow task (77 banking intents) can degrade a model's
GENERAL abilities. This runs a small battery of general-knowledge / instruction-
following prompts on BOTH the base and the fine-tuned model and compares them.

A healthy result: fine-tuned stays close to base here (it specialized without
forgetting how to be a general assistant).

Run on Colab AFTER training:
    python src/forgetting_check.py --base_model /content/qwen15_4bit \
        --adapter results/adapter/r32_lr5e4_e5
"""
import argparse
import gc
import json
import os

os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
os.environ["HF_HUB_DISABLE_XET"] = "1"

import torch
from unsloth import FastLanguageModel

from utils import load_config


# General tasks unrelated to banking. 'keywords' = any acceptable answer substring.
GENERAL_TASKS = [
    ("What is the capital of France?", ["paris"]),
    ("What is 7 multiplied by 8?", ["56"]),
    ("Translate 'thank you' into Spanish.", ["gracias"]),
    ("Which is larger, 9 or 10?", ["10", "ten"]),
    ("What is the opposite of 'hot'?", ["cold"]),
    ("What is the plural of 'mouse'?", ["mice"]),
    ("What gas do humans breathe in to survive?", ["oxygen"]),
    ("If I have 3 apples and eat 1, how many are left?", ["2", "two"]),
    ("What is the first month of the year?", ["january"]),
    ("Spell the word 'cat' backwards.", ["tac"]),
    ("Is water wet? Answer yes or no.", ["yes"]),
    ("What gas do plants absorb from the air?", ["carbon dioxide", "co2"]),
    ("Complete the rhyme: Roses are red, violets are ___", ["blue"]),
    ("How many legs does a spider have?", ["8", "eight"]),
    ("What is the chemical symbol for water?", ["h2o"]),
]


def load_model(name, cfg):
    model, tok = FastLanguageModel.from_pretrained(
        model_name=name,
        max_seq_length=cfg["model"]["max_seq_length"],
        load_in_4bit=cfg["model"]["load_in_4bit"],
        dtype=None,
    )
    FastLanguageModel.for_inference(model)
    return model, tok


def free(model):
    del model
    gc.collect()
    torch.cuda.empty_cache()


@torch.no_grad()
def generate(model, tok, prompt, max_new_tokens=64):
    inputs = tok.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=True, add_generation_prompt=True, return_tensors="pt",
    ).to(model.device)
    out = model.generate(input_ids=inputs, max_new_tokens=max_new_tokens,
                         do_sample=False, pad_token_id=tok.eos_token_id)
    return tok.decode(out[0][inputs.shape[1]:], skip_special_tokens=True).strip()


def run(model, tok):
    rows, correct = [], 0
    for prompt, keys in GENERAL_TASKS:
        ans = generate(model, tok, prompt)
        ok = any(k.lower() in ans.lower() for k in keys)
        correct += ok
        rows.append({"prompt": prompt, "answer": ans, "expected": keys, "correct": bool(ok)})
    return correct / len(GENERAL_TASKS), rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/train_config.yaml")
    ap.add_argument("--base_model", default=None)
    ap.add_argument("--adapter", required=True, help="fine-tuned adapter dir")
    args = ap.parse_args()

    cfg = load_config(args.config)
    base = args.base_model or cfg["model"]["base_model"]
    print(f"Catastrophic-forgetting check on {len(GENERAL_TASKS)} general tasks\n")

    print("== BASE ==")
    bm, bt = load_model(base, cfg)
    base_acc, base_rows = run(bm, bt)
    free(bm)
    print(f"BASE general accuracy: {base_acc:.1%}\n")

    print(f"== FINE-TUNED ({args.adapter}) ==")
    fm, ft = load_model(args.adapter, cfg)
    ft_acc, ft_rows = run(fm, ft)
    free(fm)
    print(f"FINE-TUNED general accuracy: {ft_acc:.1%}\n")

    drop = base_acc - ft_acc
    result = {
        "base_general_accuracy": round(base_acc, 4),
        "finetuned_general_accuracy": round(ft_acc, 4),
        "absolute_drop": round(drop, 4),
        "retained_fraction": round(ft_acc / base_acc, 4) if base_acc else None,
        "base_answers": base_rows,
        "finetuned_answers": ft_rows,
    }
    os.makedirs("results/eval", exist_ok=True)
    out = "results/eval/forgetting.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print("=" * 52)
    print(f"  BASE general:       {base_acc:6.1%}")
    print(f"  FINE-TUNED general: {ft_acc:6.1%}")
    print(f"  DROP:               {drop:+6.1%}", end="")
    print("   (small = little forgetting ✅)" if drop <= 0.15 else "   (large = notable forgetting ⚠️)")
    print("=" * 52)
    print(f"Saved -> {out}")


if __name__ == "__main__":
    main()
