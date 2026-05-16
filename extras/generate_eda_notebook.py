import nbformat as nbf
import os

nb = nbf.v4.new_notebook()

text = """\
# Script Distribution EDA
Goal: Count how many rows fall into each script category across all 8 part files.
"""

code1 = """\
import pandas as pd
import glob
import os
import matplotlib.pyplot as plt
import seaborn as sns

INPUT_DIR = '/Users/Agriya/Desktop/anirban-research/Partisan-Discourse-on-X-/data/retweet_data_combined_labeled_by_retweet_en_with_hinglish_bridge_split_bundle_20260406/parts'

files = sorted(glob.glob(os.path.join(INPUT_DIR, "*.csv")))
print(f"Found {len(files)} files.")
"""

code2 = """\
# We will use chunking and usecols to keep memory usage low
columns_to_read = ['script', 'translation_route', 'lid_lang']

script_counts = pd.Series(dtype=float)
route_counts = pd.Series(dtype=float)
lang_counts = pd.Series(dtype=float)
cross_tab_script_route = None

chunk_size = 500000

for f in files:
    print(f"Processing {os.path.basename(f)}...")
    for chunk in pd.read_csv(f, usecols=lambda c: c in columns_to_read, chunksize=chunk_size, on_bad_lines='skip', low_memory=False):
        # Accumulate script counts
        if 'script' in chunk.columns:
            sc = chunk['script'].fillna('Missing').value_counts()
            script_counts = script_counts.add(sc, fill_value=0)
            
        # Accumulate translation_route counts
        if 'translation_route' in chunk.columns:
            tc = chunk['translation_route'].fillna('Missing').value_counts()
            route_counts = route_counts.add(tc, fill_value=0)
            
        # Accumulate lid_lang counts
        if 'lid_lang' in chunk.columns:
            lc = chunk['lid_lang'].fillna('Missing').value_counts()
            lang_counts = lang_counts.add(lc, fill_value=0)
            
        # Cross-tab script x translation_route
        if 'script' in chunk.columns and 'translation_route' in chunk.columns:
            ct = pd.crosstab(chunk['script'].fillna('Missing'), chunk['translation_route'].fillna('Missing'))
            if cross_tab_script_route is None:
                cross_tab_script_route = ct
            else:
                cross_tab_script_route = cross_tab_script_route.add(ct, fill_value=0)

print("Finished processing all files.")
"""

code3 = """\
# Summary Tables
pd.options.display.float_format = '{:,.0f}'.format

print("--- Script Distribution ---")
script_df = script_counts.sort_values(ascending=False).to_frame(name='Count')
script_df['Percentage'] = (script_df['Count'] / script_df['Count'].sum() * 100).round(2)
display(script_df)

print("\\n--- Translation Route Distribution ---")
route_df = route_counts.sort_values(ascending=False).to_frame(name='Count')
route_df['Percentage'] = (route_df['Count'] / route_df['Count'].sum() * 100).round(2)
display(route_df)

print("\\n--- Language ID (lid_lang) Distribution ---")
lang_df = lang_counts.sort_values(ascending=False).to_frame(name='Count')
lang_df['Percentage'] = (lang_df['Count'] / lang_df['Count'].sum() * 100).round(2)
display(lang_df.head(20)) # Show top 20
"""

code4 = """\
# Visualizations
plt.figure(figsize=(10, 6))
sns.barplot(x=script_df.index, y='Count', data=script_df)
plt.title("Script Distribution")
plt.xticks(rotation=45)
plt.ylabel("Count")
plt.xlabel("Script")
plt.tight_layout()
plt.show()

plt.figure(figsize=(12, 6))
sns.barplot(x=lang_df.head(15).index, y='Count', data=lang_df.head(15))
plt.title("Top 15 Language IDs Distribution")
plt.xticks(rotation=45)
plt.ylabel("Count")
plt.xlabel("Language ID")
plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 6))
sns.barplot(x=route_df.index, y='Count', data=route_df)
plt.title("Translation Route Distribution")
plt.xticks(rotation=45)
plt.ylabel("Count")
plt.xlabel("Translation Route")
plt.tight_layout()
plt.show()
"""

code5 = """\
# Cross-tab between Script and Translation Route
print("--- Script by Translation Route Cross-Tabulation ---")
cross_tab_script_route = cross_tab_script_route.fillna(0).astype(int)
display(cross_tab_script_route)

plt.figure(figsize=(12, 8))
sns.heatmap(cross_tab_script_route, annot=True, fmt='d', cmap='YlGnBu')
plt.title("Heatmap: Script vs Translation Route")
plt.tight_layout()
plt.show()
"""

nb['cells'] = [
    nbf.v4.new_markdown_cell(text),
    nbf.v4.new_code_cell(code1),
    nbf.v4.new_code_cell(code2),
    nbf.v4.new_code_cell(code3),
    nbf.v4.new_code_cell(code4),
    nbf.v4.new_code_cell(code5)
]

with open('/Users/Agriya/Desktop/anirban-research/Partisan-Discourse-on-X-/Script_Distribution_EDA.ipynb', 'w') as f:
    nbf.write(nb, f)

print("Notebook created successfully.")
