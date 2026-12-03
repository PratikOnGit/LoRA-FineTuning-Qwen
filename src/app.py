"""
Phase 4 - A/B comparison demo (base vs fine-tuned), served with Gradio.

Loads the base model AND the fine-tuned (base + LoRA adapter), takes a customer
message, and shows both predicted intents side by side. `share=True` gives a
public URL -> perfect for the demo video and the A/B endpoint requirement.

Run on Colab (GPU):
    python src/app.py --base_model /content/qwen15_4bit \
        --adapter results/adapter/r32_lr5e4_e5
"""
import argparse
import json
import os

os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
os.environ["HF_HUB_DISABLE_XET"] = "1"

import gradio as gr
from unsloth import FastLanguageModel

from prepare_data import INSTRUCTION_TEMPLATE
from utils import load_config, normalize_label


def load_model(name, cfg):
    model, tok = FastLanguageModel.from_pretrained(
        model_name=name,
        max_seq_length=cfg["model"]["max_seq_length"],
        load_in_4bit=cfg["model"]["load_in_4bit"],
        dtype=None,
    )
    FastLanguageModel.for_inference(model)
    return model, tok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/train_config.yaml")
    ap.add_argument("--base_model", default=None)
    ap.add_argument("--adapter", default="results/adapter/r32_lr5e4_e5")
    args = ap.parse_args()

    cfg = load_config(args.config)
    base = args.base_model or cfg["model"]["base_model"]

    label_space = json.load(open(os.path.join(cfg["data"]["processed_dir"],
                                               "label_space.json"), encoding="utf-8"))
    instruction = INSTRUCTION_TEMPLATE.format(labels="\n".join(f"- {l}" for l in label_space))

    print("Loading base model ...")
    bmodel, btok = load_model(base, cfg)
    print("Loading fine-tuned model ...")
    fmodel, ftok = load_model(args.adapter, cfg)

    def classify(model, tok, message):
        msgs = [{"role": "user", "content": f"{instruction}\n\nMessage: {message}"}]
        inputs = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                                         return_tensors="pt").to(model.device)
        out = model.generate(input_ids=inputs, max_new_tokens=16, do_sample=False,
                             pad_token_id=tok.eos_token_id)
        raw = tok.decode(out[0][inputs.shape[1]:], skip_special_tokens=True)
        return normalize_label(raw, label_space) or raw.strip() or "(no answer)"

    def predict(message):
        if not message.strip():
            return "", ""
        return classify(bmodel, btok, message), classify(fmodel, ftok, message)

    examples = [
        "I tapped my card but the shop said it was declined even though I have money",
        "My salary still hasn't landed and it's two days late",
        "The ATM ate my card, what do I do now",
        "Why has an extra pound been taken when I paid abroad?",
        "Can I link my Apple Pay to this account?",
    ]

    with gr.Blocks(title="Banking Intent: Base vs Fine-tuned") as demo:
        gr.Markdown("# 🏦 Banking Intent Classifier — Base vs Fine-tuned (LoRA)\n"
                    "Same base model, same prompt. The fine-tuned adapter is the only difference.")
        inp = gr.Textbox(label="Customer message", lines=2,
                         placeholder="Type a banking customer query...")
        btn = gr.Button("Classify", variant="primary")
        with gr.Row():
            base_out = gr.Textbox(label="🔸 Base model (Qwen2.5-1.5B)")
            ft_out = gr.Textbox(label="✅ Fine-tuned (LoRA adapter)")
        gr.Examples(examples, inp)
        btn.click(predict, inputs=inp, outputs=[base_out, ft_out])
        inp.submit(predict, inputs=inp, outputs=[base_out, ft_out])

    demo.launch(share=True)


if __name__ == "__main__":
    main()
