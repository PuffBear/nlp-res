"""
Sarvam Few-Shot Stance Classification
Runs both English (265 tweets) and Hindi (100 tweets) test sets.

Usage:
    pip install requests pandas
    python run_sarvam.py --api_key sk_your_key_here

Outputs:
    sarvam_predictions.csv        (for score_predictions.py)
    sarvam_hindi_predictions.csv  (for score_hindi_predictions.py)
"""

import requests
import pandas as pd
import time
import argparse
import json
from collections import defaultdict

# ── CLI ──────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--api_key", required=True, help="Sarvam API key (sk_...)")
parser.add_argument("--model", default="sarvam-m", help="sarvam-m | sarvam-30b | sarvam-105b")
parser.add_argument("--delay", type=float, default=1.0, help="Seconds between API calls")
args = parser.parse_args()

ENDPOINT = "https://api.sarvam.ai/v1/chat/completions"
HEADERS = {
    "Authorization": f"Bearer {args.api_key}",
    "Content-Type": "application/json"
}

# ── Few-shot examples (fixed, from JSON files) ────────────────────────────────
FEW_SHOT_ENGLISH = """Entity: congress
Tweet: "This man will always attack BJP less and RJD, Congress more. SOLD OUT to Amit Shah."
Stance: Against

Entity: congress
Tweet: "Congress only can save India ❤️ #BharatJodoYatra"
Stance: For

Entity: congress
Tweet: "Breaking: Ex Mayor Hyderabad Teegala Krishna Reddy is all set to join Congress party in Telangana."
Stance: Neutral"""

FEW_SHOT_HINDI = FEW_SHOT_ENGLISH  # English examples, Hindi tweets (cross-lingual)

# ── System prompts ────────────────────────────────────────────────────────────
SYSTEM_EN = """You are a stance classifier for Indian political tweets.
Given a tweet and a target entity, classify the tweet's stance as one of:
- For: supports, praises, or defends the entity
- Against: criticizes, mocks, or opposes the entity
- Neutral: reports news or takes no clear stance
Reply with ONLY the label. No explanation."""

SYSTEM_HI = """You are a stance classifier for Indian political tweets written in Hindi.
Given a tweet and a target entity, classify the tweet's stance as one of:
- Favor: supports, praises, or defends the entity
- Against: criticizes, mocks, or opposes the entity
- Neutral: reports news or takes no clear stance
Reply with ONLY the label. No explanation."""

# ── API call ──────────────────────────────────────────────────────────────────
def classify(system_prompt, user_prompt, retries=3):
    payload = {
        "model": args.model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": user_prompt}
        ],
        "temperature": 0.0,
        "max_tokens": 10
    }
    for attempt in range(retries):
        try:
            r = requests.post(ENDPOINT, headers=HEADERS, json=payload, timeout=30)
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"].strip()
        except Exception as e:
            print(f"  [retry {attempt+1}/{retries}] Error: {e}")
            time.sleep(2 ** attempt)
    return "ERROR"

# ── English test set ──────────────────────────────────────────────────────────
def run_english():
    df = pd.read_csv("ground_truth.csv")
    results = []
    print(f"\n── English test set ({len(df)} tweets) ──")
    for i, row in df.iterrows():
        user_msg = f"""Here are examples:

{FEW_SHOT_ENGLISH}

Now classify:
Entity: {row['keyword']}
Tweet: "{row['tweet'].strip()}"
Stance:"""
        pred = classify(SYSTEM_EN, user_msg)
        results.append({"idx": i, "predicted": pred})
        if (i + 1) % 10 == 0:
            print(f"  {i+1}/{len(df)} done...")
        time.sleep(args.delay)

    out = pd.DataFrame(results).set_index("idx")
    out.to_csv("sarvam_predictions.csv")
    print(f"Saved sarvam_predictions.csv  ({len(out)} rows)")
    print("Label distribution:\n", out["predicted"].str.lower().value_counts())

# ── Hindi test set ────────────────────────────────────────────────────────────
def run_hindi():
    df = pd.read_csv("hindi_ground_truth.csv")
    results = []
    print(f"\n── Hindi test set ({len(df)} tweets) ──")
    for i, row in df.iterrows():
        user_msg = f"""Here are examples (in English for reference):

{FEW_SHOT_HINDI}

Now classify this Hindi tweet:
Entity: {row['aspect_keyword']}
Tweet: "{row['tweet_hindi'].strip()}"
Stance:"""
        pred = classify(SYSTEM_HI, user_msg)
        results.append({"idx": i, "predicted": pred})
        if (i + 1) % 10 == 0:
            print(f"  {i+1}/{len(df)} done...")
        time.sleep(args.delay)

    out = pd.DataFrame(results).set_index("idx")
    out.to_csv("sarvam_hindi_predictions.csv")
    print(f"Saved sarvam_hindi_predictions.csv  ({len(out)} rows)")
    print("Label distribution:\n", out["predicted"].str.lower().value_counts())

# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print(f"Model: {args.model}")
    run_english()
    run_hindi()
    print("\nDone. Now run score_predictions.py and score_hindi_predictions.py.")