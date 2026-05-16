import pandas as pd

# Load files
df_stance = pd.read_csv("hindi_stance_results.csv")
df_full = pd.read_csv("full_hi_en.csv")

# Keep only required columns from full_hi_en
df_cos = df_full[["en_text", "cosine_before_after"]].copy()

# Ensure numeric cosine
df_cos["cosine_before_after"] = pd.to_numeric(df_cos["cosine_before_after"], errors="coerce")

# Remove duplicates in full_hi_en (keep best cosine per en_text)
df_cos = (
    df_cos
    .sort_values("cosine_before_after", ascending=False)
    .drop_duplicates(subset="en_text", keep="first")
)

# Merge: stance.tweet == full.en_text
merged = df_stance.merge(
    df_cos,
    left_on="tweet",
    right_on="en_text",
    how="inner"   # ensures NO missing cosine rows
)

# Drop redundant key column
merged = merged.drop(columns=["en_text"])

# Filter cosine range
filtered = merged[
    (merged["cosine_before_after"] >= 0.7) &
    (merged["cosine_before_after"] <= 0.98)
].copy()

# Ensure final uniqueness on tweet
filtered = filtered.drop_duplicates(subset="tweet")

# Save
filtered.to_csv("hindi_stance_results_clean_consistent.csv", index=False)

# Report
print("Final rows:", len(filtered))
