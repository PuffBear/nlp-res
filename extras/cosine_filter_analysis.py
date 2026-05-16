import pandas as pd
import matplotlib.pyplot as plt

# ============================
# 1. Load the two datasets
# ============================

df_stance = pd.read_csv("hindi_stance_results.csv")
df_full = pd.read_csv("full_hi_en.csv")

print("Loaded stance rows:", len(df_stance))
print("Loaded translation rows:", len(df_full))


# ============================
# 2. Prepare cosine data
# ============================

df_cos = df_full[["en_text", "cosine_before_after"]].copy()
df_cos["cosine_before_after"] = pd.to_numeric(df_cos["cosine_before_after"], errors="coerce")

# Keep best cosine per sentence
df_cos = (
    df_cos.sort_values("cosine_before_after", ascending=False)
          .drop_duplicates(subset="en_text", keep="first")
)


# ============================
# 3. Merge & clean
# ============================

merged = df_stance.merge(
    df_cos,
    left_on="tweet",
    right_on="en_text",
    how="inner"
).drop(columns=["en_text"])

filtered = merged[
    (merged["cosine_before_after"] >= 0.7) &
    (merged["cosine_before_after"] <= 0.98)
].drop_duplicates(subset="tweet")

filtered.to_csv("hindi_stance_results_clean_consistent.csv", index=False)


# ============================
# 4. Data retention report
# ============================

print("\n--- DATA RETENTION REPORT ---")
print("Original stance rows:", len(df_stance))
print("After merge (has cosine):", len(merged))
print("After cosine filter:", len(filtered))
print("Dropped (no cosine):", len(df_stance) - len(merged))
print("Dropped (outside range):", len(merged) - len(filtered))
print("Final retained fraction:", round(len(filtered) / len(df_stance), 3))


# ============================
# 5. Read final CSV for analysis
# ============================

df_final = pd.read_csv("hindi_stance_results_clean_consistent.csv")
print("\nFinal dataset loaded:", df_final.shape)


# ============================
# 6. Visualization
# ============================

plt.figure(figsize=(7,4))
plt.hist(df_final["cosine_before_after"], bins=80)
plt.axvline(0.7, color="red", linestyle="--", label="Lower cutoff")
plt.axvline(0.98, color="green", linestyle="--", label="Upper cutoff")
plt.title("Cosine Similarity Distribution (Final Dataset)")
plt.xlabel("cosine_before_after")
plt.ylabel("Count")
plt.legend()
plt.tight_layout()
plt.show()

plt.figure(figsize=(7,4))
df_final.boxplot(column="cosine_before_after", by="fewshot_label_for_against")
plt.title("Cosine Similarity vs Stance")
plt.suptitle("")
plt.xlabel("Stance")
plt.ylabel("Cosine Similarity")
plt.tight_layout()
plt.show()


# ============================
# 7. High-confidence subset
# ============================

high_conf_T = df_final["cosine_before_after"].quantile(0.90)
high_conf = df_final[df_final["cosine_before_after"] >= high_conf_T]

high_conf.to_csv("hindi_stance_high_confidence.csv", index=False)

print("\nHigh-confidence cutoff:", round(high_conf_T, 4))
print("High-confidence rows:", len(high_conf))
