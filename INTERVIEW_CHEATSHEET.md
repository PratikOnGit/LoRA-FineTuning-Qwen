# Interview Cheat Sheet — Commands Explained (Layman + Technical)

For each command in the pipeline: **what it runs**, a **🗣️ layman** explanation (what you'd tell a
non-technical person), and a **🔧 technical** explanation (what you'd tell an ML interviewer).
Numbers are from this project's real run.

**One-line pitch:** *"I took a 1.5-billion-parameter open model that got banking support questions right
only 40% of the time, and with a lightweight fine-tuning method (LoRA) trained a 73 MB add-on that
pushed it to 90% — on a free GPU."*

---

## Setup commands (Colab session)

### `!pip install unsloth mlflow gradio` + `!pip install "transformers==4.57.6"` + `!pip uninstall -y hf_xet hf_transfer`
- 🗣️ **Layman:** Install the toolbox, lock one tool to a version that works, and remove two tools that
  were corrupting downloads on this machine.
- 🔧 **Technical:** Unsloth (fast/low-memory trainer), MLflow (experiment tracking), Gradio (demo UI).
  Pin `transformers==4.57.6` because v5 changed tokenizer loading and threw `JSONDecodeError`. Remove
  `hf_xet`/`hf_transfer` because the accelerated downloaders wrote 0-byte `tokenizer.json` files on the
  Colab image, so HuggingFace falls back to plain, reliable HTTP.

### `snapshot_download('unsloth/Qwen2.5-1.5B-Instruct-unsloth-bnb-4bit', local_dir='/content/qwen15_4bit')`
- 🗣️ **Layman:** Download the model once into a local folder so nothing can re-break it later.
- 🔧 **Technical:** Fetch the pre-quantized 4-bit base into a stable local path and load from there,
  so a flaky re-download can't corrupt the tokenizer mid-run. `bnb-4bit` = bitsandbytes NF4 weights.

---

## 1. Prepare the data

```bash
python src/prepare_data.py --config config/train_config.yaml
```
- 🗣️ **Layman:** Take 2,000 real banking questions, tidy them up, and split them into a study set,
  a check set, and a final exam the model never sees during training — plus 30 tricky hand-written
  questions to really test it.
- 🔧 **Technical:** Loads `banking77` (77 intents), **stratified-subsamples** ~2,000 to keep class
  balance, formats each row as instruction-following `(instruction, input, output)` with an **identical
  prompt** for fair base-vs-tuned comparison, and writes **leakage-free, stratified** 80/10/10
  train/val/test splits + a 30-example handcrafted edge-case benchmark + `label_space.json`.
- **Why it matters (interview):** *The test set is sacred — never trained on, never tuned against — so
  the 90% number is honest. Stratification prevents rare intents from vanishing from a split.*

---

## 2. Train the model (QLoRA)

```bash
python src/train.py --config config/train_config.yaml --base_model /content/qwen15_4bit \
    --lora_r 32 --lr 5e-4 --epochs 5 --run_name r32_lr5e4_e5
```
- 🗣️ **Layman:** Teach the model the 77 banking categories — but instead of retraining the whole giant
  model, we train a tiny "adapter" that clips onto it. Fast, cheap, and the result is a 73 MB file.
- 🔧 **Technical:** **QLoRA** — base weights frozen in **4-bit**, trainable low-rank **LoRA** matrices
  injected into all 7 projections (`q,k,v,o,gate,up,down`). `r=32` sets adapter capacity, `alpha=2r`
  scales it. Trained with TRL `SFTTrainer`, **loss computed only on the response** (prompt masked),
  **early stopping** on validation loss, best checkpoint restored. Logs params + loss curves to MLflow.
- **Key terms:** *LoRA = freeze W, learn W + BA where B,A are low-rank → ~1% of params trained.
  QLoRA = do that on a 4-bit-quantized base to fit consumer/free GPUs.*
- **Why it matters:** *Full fine-tuning a 1.5B model needs far more VRAM and produces a 3 GB checkpoint;
  LoRA trains ~millions of params and ships a 73 MB adapter you can hot-swap.*

### The sweep (same script, different flags)
```bash
... --lora_r 8  --lr 1e-4 --epochs 3 --run_name r8_lr1e4_e3
... --lora_r 32 --lr 5e-4 --epochs 5 --run_name r32_lr5e4_e5
```
- 🗣️ **Layman:** Try a few training recipes and keep the best one.
- 🔧 **Technical:** Hyperparameter sweep over rank / learning-rate / epochs, each logged to MLflow;
  final config chosen on **validation**, confirmed on **test** (r=8 → 78.2%, r=32 → **89.6%**).

---

## 3. Evaluate (base vs fine-tuned)

```bash
python src/evaluate.py --base_model /content/qwen15_4bit --adapter results/adapter/r32_lr5e4_e5 --split test
```
- 🗣️ **Layman:** Give the same exam to the original model and the tuned model and compare scores,
  question by question — including which ones got better and which got worse.
- 🔧 **Technical:** Runs both models on the held-out split with the **same prompt** and **exact-match**
  scoring; reports overall accuracy, **per-intent breakdown**, and **head-to-head** fixes vs
  regressions. Result: **40.4% → 89.6%, 96 fixed, 1 regression.** Saves every prediction to JSON.
- **Why it matters:** *Reporting regressions, not just the average, shows intellectual honesty — the
  one case that got worse is documented, not hidden.*

---

## 4. Catastrophic-forgetting check

```bash
python src/forgetting_check.py --base_model /content/qwen15_4bit --adapter results/adapter/r32_lr5e4_e5
```
- 🗣️ **Layman:** Make sure that after learning banking, the model didn't "forget" basic things like
  capital cities and simple math.
- 🔧 **Technical:** Runs 15 general-knowledge / instruction-following tasks on base vs tuned. Base 100%
  → tuned **86.7%** (−13.3%). A documented, acceptable specialization trade-off from the aggressive
  5-epoch config; the lighter config would forget less.
- **Why it matters:** *Fine-tuning narrowly can degrade general ability; measuring it is what separates
  a rigorous project from "I trained a model and the loss went down."*

---

## 5. LLM-as-judge (quality signal)

```bash
python src/llm_judge.py --results results/eval/r32_lr5e4_e5_test.json --n 40 --model gemini-2.5-flash
```
- 🗣️ **Layman:** Ask a second, powerful AI to blindly grade both models' answers 1–5, so we have a
  human-like quality opinion, not just a right/wrong tally.
- 🔧 **Technical:** Reuses saved predictions (no GPU), presents base vs tuned in **random A/B order**
  (blind), asks **Gemini** to score 1–5. Tuned **5.0** vs base **3.94**, tuned never loses. Free-tier
  API; preflight lists valid model ids if the name is wrong.
- **Why it matters:** *Exact-match can miss "semantically close" answers; an LLM judge adds a
  complementary, human-interpretable signal. Blinding removes order/position bias.*

---

## 6. Serve the A/B demo

```bash
python src/app.py --base_model /content/qwen15_4bit --adapter results/adapter/r32_lr5e4_e5
```
- 🗣️ **Layman:** A webpage where you type a customer message and instantly see both models' answers
  side by side.
- 🔧 **Technical:** Gradio app loads base + fine-tuned, serves a public URL, returns both predictions
  per request — the A/B comparison endpoint and the demo surface in one. Ships only the **73 MB
  adapter**; the 16 GB+ base stays frozen and shareable across many domain adapters.

---

## Inspect experiments

```python
mlflow.search_runs(experiment_names=['banking-intent-lora'])
```
- 🗣️ **Layman:** A dashboard of every training attempt and how it did.
- 🔧 **Technical:** MLflow run table — params, training/val loss curves, runtime. Makes every run
  reproducible from its logged config.

---

## Likely interview questions (crisp answers)

**Q: Why LoRA instead of full fine-tuning?**
Freezes the base; trains small low-rank matrices (~1% of params). Fits a free GPU, ships a 73 MB
adapter vs a multi-GB checkpoint, and adapters are hot-swappable on a shared base.

**Q: What is QLoRA?**
LoRA on top of a 4-bit (NF4) quantized base. The quantization slashes memory so a 1.5B–3B model
trains on a free T4; gradients still flow into the full-precision LoRA adapters.

**Q: Why `alpha = 2 × rank`?**
Common heuristic: the LoRA update is scaled by `alpha/r`, so tying alpha to rank keeps the effective
update magnitude stable as you sweep `r`.

**Q: Why target all 7 projections, not just q/v?**
Empirically it separated the 77 fine-grained intents better; MLP projections add representational
capacity for the decision boundary at negligible extra size.

**Q: How do you know it's "better" and not just "different"?**
Same prompt, same exact-match scoring, held-out test never used in training/tuning, plus per-intent
breakdown, regression count, an LLM judge, and a forgetting check. Multiple independent signals agree.

**Q: How did you prevent data leakage?**
Stratified 80/10/10 with a fixed seed; the test set is never trained on nor used for hyperparameter
selection (that's the validation set's job).

**Q: Biggest challenge?**
A bleeding-edge Colab image: new MLflow refused the file store, transformers v5 + the Xet downloader
corrupted the tokenizer (0-byte file → JSONDecodeError). I diagnosed it to the download layer, pinned
transformers, removed the fast downloaders, and loaded the base from a verified local folder.

**Q: What would you do with more time?**
Complete the 3-row sweep table (the r16 adapter was lost to a disconnect), add more training data on
the 5 benchmark regressions, and try the r8/3-epoch config to trade a little accuracy for less
forgetting if general ability matters in production.
