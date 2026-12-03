"""Shared helpers used by train.py and evaluate.py."""
import json

import yaml


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def build_user_prompt(record):
    """The user turn shown to BOTH base and fine-tuned models (identical => fair)."""
    return f"{record['instruction']}\n\nMessage: {record['input']}"


def to_chat_messages(record, include_answer):
    """Render a record as chat messages. include_answer=True for training."""
    messages = [{"role": "user", "content": build_user_prompt(record)}]
    if include_answer:
        messages.append({"role": "assistant", "content": record["output"]})
    return messages


def normalize_label(text, label_space):
    """
    Map a raw model generation to a valid intent label.
    Exact match first, then case-insensitive, then substring containment.
    Returns the matched intent or '' if none found.
    """
    t = text.strip().strip(".").strip()
    if t in label_space:
        return t
    low = t.lower()
    lut = {l.lower(): l for l in label_space}
    if low in lut:
        return lut[low]
    # the model sometimes adds words around the label -> find a contained label
    hits = [l for l in label_space if l.lower() in low]
    if hits:
        return max(hits, key=len)  # longest match = most specific
    return ""
