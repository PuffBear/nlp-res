import pandas as pd
from sklearn.metrics import (accuracy_score, f1_score, recall_score,
                              precision_score, classification_report)

# -------------------------------------------------------
# After running all 5 batches through a model, collect
# the numbered responses into a CSV:
#   idx,predicted
#   0,Favor
#   1,Against
#   ...
# Save as: chatgpt_hindi_predictions.csv / gemini_hindi_predictions.csv / sarvam_hindi_predictions.csv
# idx is 0-indexed (tweet #1 = idx 0)
# -------------------------------------------------------

ground_truth = pd.read_csv("hindi_ground_truth.csv", index_col="idx")
ground_truth['annotator_1_stance'] = ground_truth['annotator_1_stance'].str.strip().str.lower()

labels = ['favor', 'against', 'neutral']

for model in ["chatgpt", "gemini", "sarvam"]:
    try:
        preds = pd.read_csv(f"{model}_hindi_predictions.csv", index_col="idx")
        preds['predicted'] = preds['predicted'].str.strip().str.lower()

        merged = ground_truth.join(preds[['predicted']], how='inner')
        y_true = merged['annotator_1_stance']
        y_pred = merged['predicted']

        unexpected = set(y_pred.unique()) - set(labels)
        if unexpected:
            print(f"[{model}] WARNING: unexpected labels found: {unexpected}")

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