import pandas as pd
from sklearn.metrics import (accuracy_score, f1_score, 
                              recall_score, precision_score,
                              classification_report)

# -------------------------------------------------------
# INSTRUCTIONS:
# After running all 14 batches through a model, collect
# the numbered responses and paste them into a CSV with
# two columns: tweet_id (0-indexed), predicted
# Example:
#   tweet_id,predicted
#   0,Neutral
#   1,For
#   2,For
#   ...
# Save as: chatgpt_predictions.csv (or gemini_, sarvam_)
# -------------------------------------------------------

ground_truth = pd.read_csv("ground_truth.csv", index_col="tweet_id")

for model in ["chatgpt", "gemini", "sarvam"]:
    try:
        preds = pd.read_csv(f"{model}_predictions.csv", index_col="tweet_id")
        preds["predicted"] = preds["predicted"].str.strip().str.lower()
        
        merged = ground_truth.join(preds, how="inner")
        y_true = merged["stance"]
        y_pred = merged["predicted"]
        
        labels = ["for", "against", "neutral"]
        
        print(f"\n{'='*50}")
        print(f"Model: {model.upper()}  (n={len(merged)})")
        print(f"{'='*50}")
        print(f"Accuracy:          {accuracy_score(y_true, y_pred):.4f}")
        print(f"Macro F1:          {f1_score(y_true, y_pred, average='macro', labels=labels, zero_division=0):.4f}")
        print(f"Weighted F1:       {f1_score(y_true, y_pred, average='weighted', labels=labels, zero_division=0):.4f}")
        print(f"Macro Recall:      {recall_score(y_true, y_pred, average='macro', labels=labels, zero_division=0):.4f}")
        print(f"Macro Precision:   {precision_score(y_true, y_pred, average='macro', labels=labels, zero_division=0):.4f}")
        print("\nPer-class report:")
        print(classification_report(y_true, y_pred, labels=labels, zero_division=0))
        
    except FileNotFoundError:
        print(f"\n[{model}] predictions file not found — skipping.")