# LoRA Fine-Tuning Pipeline — Banking Intent Classification

Fine-tune a small open-source LLM with **QLoRA** to classify fintech customer-support
messages into one of **77 banking intents**, then prove it beats the base model.

- **Base model:** `Qwen/Qwen2.5-1.5B-Instruct` (Apache-2.0, no license gate) — bump to `Qwen2.5-3B-Instruct` via config.
- **Dataset:** [`PolyAI/banking77`](https://huggingface.co/datasets/PolyAI/banking77) (public).
- **Method:** QLoRA (4-bit) + PEFT/LoRA. Runs free on Google Colab T4.
- **Tracking:** MLflow (local, free) or W&B.
- **Metric:** exact-match intent accuracy + per-intent breakdown + LLM-as-judge.

## What this demonstrates

- Reproducible data preparation and train/evaluation pipelines
- Parameter-efficient fine-tuning with 4-bit QLoRA and PEFT/LoRA
- Head-to-head benchmark reporting and catastrophic-forgetting analysis
- Model serving through an interactive A/B Gradio application
- Local experiment tracking and Colab-first GPU workflow

## 🏆 Result
**Base 40.4% → fine-tuned 89.6%** on held-out test (+49.2 points, 96 fixes / 1 regression),
**87%** of general ability retained, **73 MB** adapter — all on a free Colab T4.

## 📄 Docs
- **[GUIDE.md](GUIDE.md)** — step-by-step: every file + every Colab cell explained.
- **[REPORT.md](REPORT.md)** — the experiment report (results, analysis, headline).
- **[INTERVIEW_CHEATSHEET.md](INTERVIEW_CHEATSHEET.md)** — every command in layman + technical terms, plus likely interview Q&A.

## Workflow: local (VSCode) vs Colab (GPU)
| Stage | Where | Why |
|---|---|---|
| Data prep, eval scripting, repo | **VSCode (local, no GPU)** | Light CPU work |
| QLoRA training, evaluation runs | **Colab free T4** | Needs GPU |

## Phase status
- [x] **Phase 1 — Data pipeline** (`src/prepare_data.py`) ✅
  - 1540 train / 192 val / 193 test + 30 handcrafted edge-case benchmark, 77 intents.
- [x] **Phase 2 — Training pipeline** (`src/train.py`, `notebooks/colab_train.ipynb`) ✅
  - QLoRA 4-bit, MLflow tracking, early stopping, best-checkpoint, CLI-driven sweep. *(runs on Colab)*
- [x] **Phase 3 — Evaluate** — accuracy/per-intent/head-to-head (`src/evaluate.py`) ✅, forgetting check (`src/forgetting_check.py`) ✅, LLM-judge via Gemini (`src/llm_judge.py`) ✅
  - **Winner: `r32_lr5e4_e5` — base 40.4% → fine-tuned 89.6% on test (+49.2%), 96 fixed / 1 regression.**
- [x] **Phase 4 — Inference serving** — adapter packaged (`results/adapter/r32_lr5e4_e5`, 73 MB) ✅; A/B demo app (`src/app.py`, Gradio) ✅
- [x] **Phase 5 — Experiment report** ([REPORT.md](REPORT.md)) + reproducible pipeline ([GUIDE.md](GUIDE.md)) ✅
- [ ] **Phase 6 — Demo video + portfolio writeup** (record <4 min; script in the final message).

## Project layout
```
config/train_config.yaml   # single source of truth
src/prepare_data.py        # Phase 1 (local)
src/train.py               # Phase 2 (Colab)
src/evaluate.py            # Phase 3 accuracy / head-to-head
src/forgetting_check.py    # Phase 3 catastrophic forgetting
src/llm_judge.py           # Phase 3 LLM-as-judge (Gemini)
src/app.py                 # Phase 4 A/B Gradio demo
notebooks/colab_train.ipynb  # Colab driver (run cells 0a-0d after every reconnect)
REPORT.md  GUIDE.md        # report + full walkthrough
```

## Reproduce
```bash
# Local (CPU): data
python -m pip install -r requirements.txt
python src/prepare_data.py --config config/train_config.yaml
# Colab (T4): open notebooks/colab_train.ipynb, run cells 0a-0d, then Phases 2-4.
```
Everything is driven by `config/train_config.yaml` — one file, fully reproducible. See **[GUIDE.md](GUIDE.md)**.
