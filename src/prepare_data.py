"""
Phase 1 - Data pipeline for Banking77 intent classification.

What it does:
  1. Downloads the banking77 dataset from Hugging Face.
  2. Stratified-subsamples to `total_examples` (keeps intent balance).
  3. Formats each row into instruction-following format (instruction, input, output).
  4. Builds leakage-free 80/10/10 train/val/test splits.
  5. Writes a small handcrafted edge-case benchmark (hard/ambiguous queries).

Run (locally, no GPU needed):
    python src/prepare_data.py --config config/train_config.yaml

Outputs (JSONL) land in data/processed/:
    train.jsonl  val.jsonl  test.jsonl  benchmark.jsonl  label_space.json
"""
import argparse
import json
import os
import random
from collections import defaultdict

import yaml
from datasets import load_dataset
from sklearn.model_selection import train_test_split


# The exact instruction each example (base model AND fine-tuned) will see.
# Keeping it identical for both models is what makes the comparison fair.
INSTRUCTION_TEMPLATE = (
    "You are a banking customer-support intent classifier. "
    "Classify the customer's message into exactly ONE of the following intents. "
    "Respond with ONLY the intent label, nothing else.\n\n"
    "Intents:\n{labels}"
)


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_record(query, label, label_block):
    """One instruction-following example."""
    return {
        "instruction": INSTRUCTION_TEMPLATE.format(labels=label_block),
        "input": query.strip(),
        "output": label,
    }


def stratified_subsample(texts, labels, n_total, seed):
    """Take up to n_total examples while preserving per-intent proportions."""
    by_label = defaultdict(list)
    for t, l in zip(texts, labels):
        by_label[l].append(t)

    rng = random.Random(seed)
    n_labels = len(by_label)
    per_label = max(1, n_total // n_labels)

    sub_texts, sub_labels = [], []
    for l, items in by_label.items():
        rng.shuffle(items)
        for t in items[:per_label]:
            sub_texts.append(t)
            sub_labels.append(l)
    return sub_texts, sub_labels


HANDCRAFTED = [
    # (query, gold_intent) - edge cases, ambiguity, and known failure modes.
    ("I tapped my card but the shop said it was declined even though I have money", "declined_card_payment"),
    ("Why has an extra pound been taken when I paid abroad?", "extra_charge_on_statement"),
    ("My salary still hasn't landed and it's two days late", "balance_not_updated_after_bank_transfer"),
    ("Can I use this card when I travel to Japan next month?", "country_support"),
    ("The app says my transfer is still pending after an hour", "pending_transfer"),
    ("I think someone else used my card, there are charges I don't recognise", "card_payment_not_recognised"),
    ("How long until my new card gets to me?", "card_arrival"),
    ("The exchange rate you used looks worse than Google's rate", "exchange_rate"),
    ("I want to add money using my Visa debit", "top_up_by_card_charge"),
    ("My contactless suddenly stopped working at the till", "contactless_not_working"),
    ("Took cash out but it hasn't shown up on my account", "cash_withdrawal_not_recognised"),
    ("I need to send money to a friend in Germany", "transfer_into_account"),
    ("Can I get a second card for my partner?", "getting_spare_card"),
    ("The ATM ate my card, what do I do now", "card_swallowed"),
    ("I was charged twice for the same coffee", "transaction_charged_twice"),
    ("How do I change the PIN, I keep forgetting it", "change_pin"),
    ("Is my personal information safe with you?", "verify_source_of_funds"),
    ("My top up is stuck as reverted", "topping_up_by_card"),
    ("Payment to a merchant failed but money left my account", "reverted_card_payment?"),
    ("I'd like to close my account and withdraw everything", "terminate_account"),
    ("Why do I need to verify my identity again?", "why_verify_identity"),
    ("The virtual card numbers aren't working online", "virtual_card_not_working"),
    ("Can I link my Apple Pay to this account?", "apple_pay_or_google_pay"),
    ("I got charged a fee for taking out cash", "cash_withdrawal_charge"),
    ("When will my direct debit come out?", "direct_debit_payment_not_recognised"),
    ("My card is about to expire, will you send a new one automatically?", "card_about_to_expire"),
    ("I entered the wrong amount on a transfer, can I cancel it?", "cancel_transfer"),
    ("The money I was refunded hasn't arrived", "Refund_not_showing_up"),
    ("Do you support receiving salary from my employer?", "receiving_money"),
    ("I topped up but the balance is wrong", "top_up_failed"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/train_config.yaml")
    args = ap.parse_args()

    cfg = load_config(args.config)
    seed = cfg["seed"]
    dcfg = cfg["data"]
    os.makedirs(dcfg["processed_dir"], exist_ok=True)

    print(f"Loading dataset: {dcfg['dataset_name']} ...")
    ds = load_dataset(dcfg["dataset_name"])
    label_names = ds["train"].features["label"].names  # list[str], 77 intents

    label_block = "\n".join(f"- {name}" for name in label_names)

    # --- subsample from the HF train split (stratified) ---
    texts = ds["train"]["text"]
    label_ids = ds["train"]["label"]
    labels = [label_names[i] for i in label_ids]

    texts, labels = stratified_subsample(texts, labels, dcfg["total_examples"], seed)
    print(f"Subsampled to {len(texts)} examples across {len(set(labels))} intents.")

    # --- leakage-free 80/10/10 split (stratified) ---
    val_test_frac = dcfg["val_ratio"] + dcfg["test_ratio"]
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(
        texts, labels, test_size=val_test_frac, random_state=seed, stratify=labels
    )
    rel_test = dcfg["test_ratio"] / val_test_frac
    X_val, X_te, y_val, y_te = train_test_split(
        X_tmp, y_tmp, test_size=rel_test, random_state=seed, stratify=y_tmp
    )

    splits = {
        "train": (X_tr, y_tr),
        "val": (X_val, y_val),
        "test": (X_te, y_te),
    }

    for name, (X, y) in splits.items():
        path = os.path.join(dcfg["processed_dir"], f"{name}.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            for q, lab in zip(X, y):
                f.write(json.dumps(build_record(q, lab, label_block)) + "\n")
        print(f"  wrote {len(X):5d} -> {path}")

    # --- handcrafted edge-case benchmark ---
    valid = set(label_names)
    bench_path = os.path.join(dcfg["processed_dir"], "benchmark.jsonl")
    kept, skipped = 0, []
    with open(bench_path, "w", encoding="utf-8") as f:
        for q, lab in HANDCRAFTED:
            if lab not in valid:
                skipped.append(lab)   # label typo guard -> fix before trusting the benchmark
                continue
            f.write(json.dumps(build_record(q, lab, label_block)) + "\n")
            kept += 1
    print(f"  wrote {kept:5d} -> {bench_path}  (handcrafted edge cases)")
    if skipped:
        print(f"  WARNING: {len(skipped)} handcrafted labels not in label space, fix these: {skipped}")

    # --- save label space for eval-time validation ---
    lab_path = os.path.join(dcfg["processed_dir"], "label_space.json")
    with open(lab_path, "w", encoding="utf-8") as f:
        json.dump(label_names, f, indent=2)
    print(f"  wrote label space ({len(label_names)} intents) -> {lab_path}")

    print("\nPhase 1 data pipeline complete.")


if __name__ == "__main__":
    main()
