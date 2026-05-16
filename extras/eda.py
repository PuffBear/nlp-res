import pandas as pd
import glob
import os
import matplotlib.pyplot as plt
import seaborn as sns

INPUT_DIR = '/Users/Agriya/Desktop/anirban-research/Partisan-Discourse-on-X-/data/retweet_data_combined_labeled_by_retweet_en_with_hinglish_bridge_split_bundle_20260406/parts'

files = glob.glob(os.path.join(INPUT_DIR, "*.csv"))
print(f"Found {len(files)} files.")

sample_dfs = []
for f in files:
    print(f"Processing {f}...")
    try:
        # We read a random sample or just the first few thousands.
        # Let's read first 100,000 lines from each to get a solid sample
        df = pd.read_csv(f, on_bad_lines='skip', nrows=100000, low_memory=False)
        sample_dfs.append(df)
    except Exception as e:
        print(f"Error reading {f}: {e}")

if len(sample_dfs) == 0:
    print("No data extracted.")
    exit(1)

combined_df = pd.concat(sample_dfs, ignore_index=True)
print(f"\nTotal rows in sample: {len(combined_df)}")

print("\n--- Data Types ---")
print(combined_df.dtypes)

print("\n--- Missing Values ---")
print(combined_df.isnull().sum())

print("\n--- Categorical columns (Value Counts) ---")
categorical_cols = ['retweet_party', 'lid_lang', 'translation_route', 'xlit_lang', 'nllb_src_lang', 'script', 'translation_engine']
for col in categorical_cols:
    if col in combined_df.columns:
        print(f"\nValue counts for {col}:")
        print(combined_df[col].value_counts(dropna=False).head(10))

print("\n--- Numerical Columns ---")
print(combined_df.describe())

# Save plots
os.makedirs('eda_plots', exist_ok=True)
if 'retweet_party' in combined_df.columns:
    plt.figure(figsize=(10,6))
    sns.countplot(data=combined_df, x='retweet_party', order=combined_df['retweet_party'].value_counts().index[:10])
    plt.title("Distribution of Retweet Party (Top 10)")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig('eda_plots/retweet_party_distribution.png')
    plt.close()

if 'lid_lang' in combined_df.columns:
    plt.figure(figsize=(12,6))
    sns.countplot(data=combined_df, x='lid_lang', order=combined_df['lid_lang'].value_counts().index[:15])
    plt.title("Top 15 Detected Languages")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig('eda_plots/language_distribution.png')
    plt.close()
    
if 'translation_route' in combined_df.columns:
    plt.figure(figsize=(10,6))
    sns.countplot(data=combined_df, x='translation_route', order=combined_df['translation_route'].value_counts().index[:10])
    plt.title("Distribution of Translation Route")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig('eda_plots/translation_route_distribution.png')
    plt.close()

print("\nEDA completed. Plots saved in eda_plots/ directory.")
