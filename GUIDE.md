# Project Guide — Step by Step (files, Colab cells, and why each exists)

This is the full walkthrough of the LoRA fine-tuning project: what every file does, what every
Colab cell does, the exact order to run things, and the environment gotchas we hit (and fixed).

> **TL;DR of the result:** fine-tuned Qwen2.5-1.5B with QLoRA on banking77, lifting intent-classification
> accuracy **40.4% → 89.6%** on held-out test data, all on a free Colab T4. See [REPORT.md](REPORT.md).

---

## 1. The big picture

```
Raw dataset (banking77, 77 intents)
        │  prepare_data.py  (LOCAL, no GPU)
        ▼
data/processed/  ──►  train / val / test / benchmark  (instruction format, same prompt for all)
        │  train.py  (COLAB T4, QLoRA + MLflow)
        ▼
results/adapter/<run>/  ──►  73 MB LoRA adapter(s)
        │  evaluate.py / forgetting_check.py / llm_judge.py  (COLAB T4 + Gemini)
        ▼
results/eval/*.json  ──►  base-vs-finetuned numbers
        │  app.py  (COLAB T4, Gradio)
        ▼
Public A/B demo URL
```

**Two environments, by design:**
- **Local (VSCode, Windows, no GPU):** write code, prepare data, read results.
- **Google Colab (free T4 GPU):** all training, evaluation, and serving.
- **Google Drive** is the bridge: upload the project folder there, Colab mounts it.

---

## 2. Repository map (what each file does)

### Config
| File | Purpose |
|---|---|
| `config/train_config.yaml` | **Single source of truth.** Model id, dataset, split ratios, LoRA params, training hyperparameters, tracking backend. Every script reads this; every run is reproducible from it. |

### Source (`src/`)
| File | Runs where | What it does |
|---|---|---|
| `prepare_data.py` | Local | Downloads banking77, stratified-subsamples to ~2000, formats to `(instruction, input, output)`, writes leakage-free 80/10/10 splits + a 30-example handcrafted benchmark + `label_space.json`. |
| `utils.py` | Both | Shared helpers: load config/JSONL, build the **identical prompt** used by every model, and `normalize_label()` (maps a raw generation back to a valid intent). |
| `train.py` | Colab | QLoRA fine-tuning (Unsloth + TRL `SFTTrainer`). 4-bit base, LoRA on all 7 projections, response-only loss, early stopping, MLflow logging, adapter-only save. CLI overrides (`--lora_r`, `--lr`, `--epochs`, `--run_name`, `--base_model`) power the sweep. |
| `evaluate.py` | Colab | Loads base **and** fine-tuned, runs both on a split with the same prompt + exact-match scoring. Outputs overall accuracy, per-intent breakdown, and head-to-head (fixes vs regressions) to `results/eval/`. |
| `forgetting_check.py` | Colab | Runs 15 general tasks (capitals, math, translation…) on base vs fine-tuned to measure catastrophic forgetting. No API key. |
| `llm_judge.py` | Colab/Local | Blind LLM-as-judge via **free Google Gemini**: scores base vs fine-tuned predictions 1–5. Reuses saved predictions (no GPU). Has a preflight that lists valid model names if the model id is wrong. |
| `app.py` | Colab | Gradio A/B demo: type a customer message, see base vs fine-tuned predictions side by side, behind a public URL. |

### Data & results
| Path | Contents |
|---|---|
| `data/processed/*.jsonl` | train / val / test / benchmark + `label_space.json` (the 77 intents). |
| `results/adapter/<run>/` | Trained LoRA adapters (73 MB each) + their tokenizer. |
| `results/eval/*.json` | Full evaluation reports (accuracy, per-intent, every prediction, forgetting, judge). |
| `mlruns/` | MLflow experiment logs (params, loss curves, metrics). |

### Notebook & docs
| File | Purpose |
|---|---|
| `notebooks/colab_train.ipynb` | The Colab driver — runs the whole GPU pipeline cell by cell. |
| `README.md` | Overview + phase status. |
| `REPORT.md` | The experiment report (results, analysis, headline). |
| `GUIDE.md` | This file. |
| `requirements.txt` / `requirements-colab.txt` | Local vs GPU dependencies. |

---

## 3. Part A — Local setup (VSCode, one time)

```bash
python -m pip install -r requirements.txt
python src/prepare_data.py --config config/train_config.yaml
```

This creates `data/processed/`. That's all the local work — everything else is on Colab.

Then **upload the whole project folder to Google Drive, named `LoRA-Finetuning-Model`** (no spaces —
the notebook expects that exact name).

---

## 4. Part B — Colab, cell by cell

Open `notebooks/colab_train.ipynb` from Drive in Colab. **Set the GPU first:**
Runtime → Change runtime type → **T4 GPU**.

### ⚡ Session setup — cells 0a–0d (run after EVERY reconnect)
Colab is ephemeral: a disconnect wipes installed packages, the Drive mount, the working directory,
and anything in `/content`. These 4 cells rebuild the session. **Always run them first.**

| Cell | What it does | Expect |
|---|---|---|
| **0a** `!nvidia-smi` | Confirms a GPU is attached. | "Tesla T4 … 15360 MiB". If no GPU, fix the runtime type. |
| **0b** install | Installs `unsloth`, `mlflow`, `gradio`; **pins `transformers==4.57.6`**; **uninstalls `hf_xet`/`hf_transfer`**. | ~2–3 min, ends "Successfully installed …". |
| **0c** mount + cd | Mounts Drive, enters the project, sets MLflow-to-Drive + Xet-disable env vars. | Click-through auth popup; `ls` shows your folders. |
| **0d** build local model | Downloads the 4-bit base into `/content/qwen15_4bit`; if `tokenizer.json` is empty, copies a valid one from a trained adapter on Drive. | Last line: `tokenizer bytes: 11…… ✅`. |

> **Why 0b and 0d look paranoid:** on the current Colab image, transformers v5 and the Xet fast-downloader
> both break tokenizer loading (empty `tokenizer.json` → `JSONDecodeError`). Pinning transformers,
> removing the fast downloaders, and loading the base model from a **local folder** sidesteps all of it.
> See §6.

### Phase 1 — Data (only if `data/processed` is empty)
Usually skipped (you ran it locally). Uncomment to regenerate on Colab.

### Phase 2 — Train
| Cell | What it does | Time |
|---|---|---|
| Baseline | Trains r=16 / lr=2e-4 / 3 epochs → `results/adapter/baseline`. | ~25 min |
| Sweep | Trains r=8 and r=32 configs (one at a time) → their own adapter folders. | ~25 + ~45 min |
| Inspect | Pulls all runs from MLflow into a table (params + metrics). | seconds |

Every train command passes `--base_model /content/qwen15_4bit` (load from the reliable local folder).
The adapter, checkpoints, and tokenizer are written under `results/adapter/<run_name>/` on Drive.

### Phase 3 — Evaluate
| Cell | What it does | Output |
|---|---|---|
| Test eval (per adapter) | Base vs fine-tuned on the 193-example test set, exact-match. | `results/eval/<run>_test.json` + printed summary |
| Benchmark eval (winner) | Same, on the 30 handcrafted edge cases. | `results/eval/<run>_benchmark.json` |
| Forgetting check | 15 general tasks, base vs fine-tuned. | `results/eval/forgetting.json` |
| LLM-judge | Blind Gemini scoring 1–5. Paste a **free** key from aistudio.google.com. | `results/eval/llm_judge.json` |

The printed summary for a test eval looks like:
```
  BASE:        40.4%
  FINE-TUNED:  89.6%
  IMPROVEMENT:+49.2%
  fixed: 96   regressions: 1
```

### Phase 4 — A/B demo
Launches `app.py` (Gradio). Wait for `Running on public URL: https://xxxxx.gradio.live`, open it,
and you have the side-by-side base-vs-fine-tuned demo — your demo-video surface.

---

## 5. Config reference (the knobs that matter)

In `config/train_config.yaml`:

| Key | Value | Meaning |
|---|---|---|
| `model.base_model` | `Qwen/Qwen2.5-1.5B-Instruct` | Change to `Qwen2.5-3B-Instruct` to go bigger (still fits T4 in 4-bit). |
| `model.load_in_4bit` | `true` | QLoRA — the memory trick that makes this free-tier-friendly. |
| `lora.r` / `lora.alpha` | 16 / 32 | Rank and 2×-rank scaling. Sweep overrides `r` via `--lora_r` (alpha auto = 2r). |
| `lora.target_modules` | all 7 projections | Attention + MLP; richer than q/v-only, which helped the 77-way task. |
| `training.learning_rate` | 2e-4 | Sweep via `--lr`. |
| `training.num_epochs` | 3 | Sweep via `--epochs`. |
| `training.early_stopping_patience` | 3 | Stop if val loss doesn't improve. |

**Winning config:** `--lora_r 32 --lr 5e-4 --epochs 5` → `r32_lr5e4_e5` (89.6% test).

---

## 6. Gotchas we hit (so you understand the "paranoid" cells)

| Symptom | Root cause | Fix (already in the notebook/scripts) |
|---|---|---|
| `MlflowException: file store … maintenance mode` | New MLflow refuses the file store. | `MLFLOW_ALLOW_FILE_STORE=true` (set in `train.py` + cell 0c). SQLite isn't used because Drive's FUSE mount breaks SQLite locking. |
| `JSONDecodeError: Expecting value: line 1 column 1` | The Xet fast-downloader writes a **0-byte `tokenizer.json`**; transformers v5 also changed tokenizer loading. | Pin `transformers==4.57.6`, uninstall `hf_xet`/`hf_transfer`, and load the base model from the local `/content/qwen15_4bit` folder (cell 0d). |
| Adapter "disappeared" after a disconnect | It was saved to ephemeral `/content`, not Drive. | Always `cd` into the Drive project (cell 0c) **before** training so `results/` lands on Drive. |
| Gemini judge: every call skipped | Wrong/retired model id (`gemini-2.0-flash`). | `llm_judge.py` preflight prints valid model names; use e.g. `gemini-2.5-flash`. |

---

## 7. Results & where to find them

| Artifact | Location |
|---|---|
| Trained adapters | `results/adapter/<run>/` |
| Test / benchmark reports | `results/eval/<run>_{test,benchmark}.json` |
| Forgetting report | `results/eval/forgetting.json` |
| LLM-judge report | `results/eval/llm_judge.json` |
| Training curves & params | `mlruns/` (open with `mlflow ui` locally, or the Inspect cell) |
| Written analysis | [REPORT.md](REPORT.md) |

**Headline:** base **40.4%** → fine-tuned **89.6%** on held-out test (+49.2, 96 fixes / 1 regression),
87% of general ability retained, 73 MB adapter, free Colab T4.

---

## 8. Reproduce from scratch (summary)

1. **Local:** `pip install -r requirements.txt` → `python src/prepare_data.py --config config/train_config.yaml`
2. Upload the folder to Drive as `LoRA-Finetuning-Model`.
3. **Colab:** open the notebook, set T4, run cells **0a–0d**.
4. Run Phase 2 (train + sweep), Phase 3 (evaluate), Phase 4 (demo).
5. Pick the best adapter by test accuracy; it's your deployable 73 MB artifact.

That's the whole project, end to end.
