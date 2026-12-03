"""
Phase 3 - LLM-as-judge (Google Gemini, free tier).

Beyond exact-match accuracy, a strong model gives a human-interpretable quality
signal. For each example we show the customer message, the gold intent, and the
two predicted intents (base vs fine-tuned) in RANDOM order (A/B) so the judge is
blind to which model is which. The judge scores each 1-5.

Reuses predictions already saved by evaluate.py -> NO GPU needed.

Setup (free key from https://aistudio.google.com/app/apikey):
    pip install google-genai
    export GEMINI_API_KEY=...        # or set in the Colab cell

Run:
    python src/llm_judge.py --results results/eval/r32_lr5e4_e5_test.json --n 40
"""
import argparse
import json
import os
import random
import re
import time

from google import genai


JUDGE_PROMPT = """You are evaluating a banking customer-support intent classifier.

Customer message:
"{message}"

The correct intent is: {gold}

Two systems predicted an intent:
  A: {a}
  B: {b}

For EACH prediction, give a quality score from 1 to 5:
  5 = exactly correct intent
  3 = related but not the precise intent
  1 = wrong / unrelated intent

Respond with ONLY a JSON object, no other text:
{{"score_A": <1-5>, "score_B": <1-5>}}"""


def parse_scores(text):
    """Pull {"score_A":x,"score_B":y} out of the model's reply."""
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
        return int(d["score_A"]), int(d["score_B"])
    except Exception:  # noqa: BLE001
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True, help="an eval JSON from evaluate.py")
    ap.add_argument("--n", type=int, default=40, help="how many examples to judge")
    ap.add_argument("--model", default="gemini-2.0-flash")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise SystemExit("Set GEMINI_API_KEY (free key: https://aistudio.google.com/app/apikey)")
    client = genai.Client(api_key=api_key)

    # Preflight: verify key + model BEFORE the loop, and surface the real error.
    try:
        client.models.generate_content(model=args.model, contents="Reply with OK.")
    except Exception as e:  # noqa: BLE001
        print(f"\nPreflight failed for model '{args.model}': {type(e).__name__}: {e}\n")
        print("Models on your key that support generateContent:")
        try:
            for m in client.models.list():
                actions = getattr(m, "supported_actions", None) or []
                if not actions or "generateContent" in actions:
                    print("   ", m.name)
        except Exception as e2:  # noqa: BLE001
            print("   (could not list models:", e2, ")")
        raise SystemExit("\nFix --model (use one of the names above) or the key, then re-run.")

    data = json.load(open(args.results, encoding="utf-8"))
    base_preds = data["base_predictions"]
    ft_preds = data["finetuned_predictions"]

    rng = random.Random(args.seed)
    idx = list(range(len(base_preds)))
    rng.shuffle(idx)
    idx = idx[: args.n]

    base_scores, ft_scores, ft_wins, details = [], [], 0, []
    for k, i in enumerate(idx):
        b, f = base_preds[i], ft_preds[i]
        # blind: randomly place base/ft into slots A/B
        base_is_a = rng.random() < 0.5
        a = b["pred"] or "(no answer)" if base_is_a else f["pred"] or "(no answer)"
        bb = f["pred"] or "(no answer)" if base_is_a else b["pred"] or "(no answer)"
        prompt = JUDGE_PROMPT.format(message=b["input"], gold=b["gold"], a=a, b=bb)

        scores, last_err = None, None
        for attempt in range(3):
            try:
                resp = client.models.generate_content(model=args.model, contents=prompt)
                scores = parse_scores(resp.text)
                if scores:
                    break
                last_err = f"unparseable reply: {resp.text[:100]!r}"
            except Exception as e:  # noqa: BLE001  (rate limit / transient)
                last_err = f"{type(e).__name__}: {e}"
                time.sleep(2 * (attempt + 1))
        if not scores:
            print(f"  [skip] {i}: {last_err}")
            continue

        sa, sb = scores
        base_s = sa if base_is_a else sb
        ft_s = sb if base_is_a else sa
        base_scores.append(base_s)
        ft_scores.append(ft_s)
        ft_wins += int(ft_s > base_s)
        details.append({"input": b["input"], "gold": b["gold"],
                        "base_pred": b["pred"], "ft_pred": f["pred"],
                        "base_score": base_s, "ft_score": ft_s})
        if (k + 1) % 10 == 0:
            print(f"  judged {k + 1}/{len(idx)}")
        time.sleep(0.5)  # stay under free-tier rate limits

    n = len(base_scores)
    result = {
        "judge_model": args.model,
        "n_judged": n,
        "base_avg_score": round(sum(base_scores) / n, 3) if n else None,
        "finetuned_avg_score": round(sum(ft_scores) / n, 3) if n else None,
        "finetuned_win_rate": round(ft_wins / n, 3) if n else None,
        "details": details,
    }
    os.makedirs("results/eval", exist_ok=True)
    out = "results/eval/llm_judge.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print("=" * 52)
    print(f"  Judge: {args.model}   (n={n})")
    print(f"  BASE avg quality:       {result['base_avg_score']}/5")
    print(f"  FINE-TUNED avg quality: {result['finetuned_avg_score']}/5")
    print(f"  Fine-tuned wins:        {result['finetuned_win_rate']:.0%} of examples")
    print("=" * 52)
    print(f"Saved -> {out}")


if __name__ == "__main__":
    main()
