#!/usr/bin/env python3
"""
Cross-lingual embedding alignment eval on a large CSV.

Assumes:
- tweet      = Hindi/Roman-Hindi original text
- en_text    = English translation (row-aligned to tweet)
- script     = writing system label (e.g., "devanagari", "roman", etc.)

Outputs:
- results_summary.csv : overall metrics for each model
- results_by_script.csv : metrics split by script
- sampled_eval_rows.csv : the sampled rows used for the experiment

Metrics:
- Recall@1, Recall@5, Recall@10, MRR (Hindi -> retrieve correct English translation)
- Pair vs non-pair separation: pos_mean/med, neg_mean/med, delta, AUC, Cohen's d

Notes:
- Uses 5,000 rows by default, stratified 50/50 by `script` when possible.
- Computes full NxN similarity matrix (5000x5000 = 25M floats), OK on most machines.
  If you run out of RAM, reduce --n (e.g., 3000).
"""

import argparse
import os
import sys
import math
import numpy as np
import pandas as pd

from sentence_transformers import SentenceTransformer
from sklearn.metrics import roc_auc_score


def normalize(mat: np.ndarray) -> np.ndarray:
    mat = mat.astype(np.float32, copy=False)
    norms = np.linalg.norm(mat, axis=1, keepdims=True) + 1e-12
    return mat / norms


def recall_at_k(sim: np.ndarray, k: int) -> float:
    # sim: NxN, correct match is diagonal
    n = sim.shape[0]
    if k >= n:
        return 1.0
    # argpartition gives top-k indices (unordered within top-k)
    topk = np.argpartition(-sim, kth=k - 1, axis=1)[:, :k]
    correct = np.arange(n)[:, None]
    return float(np.mean((topk == correct).any(axis=1)))


def mrr(sim: np.ndarray) -> float:
    # rank of diagonal element per row
    n = sim.shape[0]
    order = np.argsort(-sim, axis=1)
    diag = np.arange(n)[:, None]
    ranks = np.where(order == diag)[1] + 1  # 1-indexed ranks
    return float(np.mean(1.0 / ranks))


def pair_nonpair_stats(U: np.ndarray, V: np.ndarray, neg_per: int = 10, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    n = U.shape[0]
    pos = np.sum(U * V, axis=1)  # cosine since vectors are normalized

    # Sample negatives: for each i, pick `neg_per` js != i
    neg_scores = np.empty(n * neg_per, dtype=np.float32)
    idx = 0
    all_idx = np.arange(n)

    for i in range(n):
        # choose without replacement among n-1 indices
        if n <= 1:
            break
        # fast: sample from all then fix collisions
        js = rng.choice(all_idx, size=min(neg_per, n - 1), replace=False)
        js = js[js != i]
        # in the rare case i got included and removed, top-up
        while js.size < min(neg_per, n - 1):
            j = int(rng.integers(0, n))
            if j != i and j not in js:
                js = np.append(js, j)
        s = U[i].dot(V[js].T)
        take = s.shape[0]
        neg_scores[idx:idx + take] = s
        idx += take

    neg = neg_scores[:idx]

    pos_mean, neg_mean = float(pos.mean()), float(neg.mean())
    delta = pos_mean - neg_mean
    pooled = math.sqrt((float(pos.var()) + float(neg.var())) / 2.0) + 1e-12
    cohen_d = (pos_mean - neg_mean) / pooled

    y = np.concatenate([np.ones_like(pos, dtype=np.int32), np.zeros_like(neg, dtype=np.int32)])
    s = np.concatenate([pos.astype(np.float32), neg.astype(np.float32)])
    auc = float(roc_auc_score(y, s))

    return {
        "pos_mean": pos_mean,
        "pos_median": float(np.median(pos)),
        "neg_mean": neg_mean,
        "neg_median": float(np.median(neg)),
        "delta": float(delta),
        "auc": auc,
        "cohen_d": float(cohen_d),
        "n_pos": int(pos.shape[0]),
        "n_neg": int(neg.shape[0]),
    }


def stratified_sample(df: pd.DataFrame, n: int, seed: int = 0) -> pd.DataFrame:
    """
    Sample ~50/50 from the two most common script values.
    If only one script exists, sample randomly.
    """
    rng = np.random.default_rng(seed)

    if "script" not in df.columns:
        return df.sample(n=min(n, len(df)), random_state=seed).reset_index(drop=True)

    vc = df["script"].astype(str).value_counts()
    if len(vc) == 0:
        return df.sample(n=min(n, len(df)), random_state=seed).reset_index(drop=True)

    if len(vc) == 1:
        return df.sample(n=min(n, len(df)), random_state=seed).reset_index(drop=True)

    # pick two most common scripts
    s1, s2 = vc.index[0], vc.index[1]
    df1 = df[df["script"].astype(str) == s1]
    df2 = df[df["script"].astype(str) == s2]

    n1 = n // 2
    n2 = n - n1

    take1 = min(n1, len(df1))
    take2 = min(n2, len(df2))

    # if one group is small, fill remainder from the other
    rem = n - (take1 + take2)
    if rem > 0:
        if len(df1) - take1 >= rem:
            take1 += rem
        elif len(df2) - take2 >= rem:
            take2 += rem
        else:
            # fall back: sample as much as possible overall
            pass

    samp1 = df1.sample(n=take1, random_state=seed) if take1 > 0 else df1.iloc[:0]
    samp2 = df2.sample(n=take2, random_state=seed + 1) if take2 > 0 else df2.iloc[:0]
    out = pd.concat([samp1, samp2], axis=0)
    out = out.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    # if still short (e.g., rare scripts), top up randomly
    if len(out) < min(n, len(df)):
        needed = min(n, len(df)) - len(out)
        remaining = df.drop(out.index, errors="ignore")
        if needed > 0 and len(remaining) > 0:
            topup = remaining.sample(n=min(needed, len(remaining)), random_state=seed + 2)
            out = pd.concat([out, topup], axis=0).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return out


def eval_model(df: pd.DataFrame, model_name: str, batch_size: int = 64, seed: int = 0) -> dict:
    model = SentenceTransformer(model_name)

    tweets = df["tweet"].astype(str).tolist()
    ens = df["en_text"].astype(str).tolist()

    U = model.encode(tweets, batch_size=batch_size, show_progress_bar=True, convert_to_numpy=True, normalize_embeddings=False)
    V = model.encode(ens, batch_size=batch_size, show_progress_bar=True, convert_to_numpy=True, normalize_embeddings=False)

    U = normalize(U)
    V = normalize(V)

    sim = U @ V.T  # NxN

    metrics = {
        "model": model_name,
        "n": int(len(df)),
        "R@1": recall_at_k(sim, 1),
        "R@5": recall_at_k(sim, 5),
        "R@10": recall_at_k(sim, 10),
        "MRR": mrr(sim),
    }
    metrics.update(pair_nonpair_stats(U, V, neg_per=10, seed=seed))
    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="Path to CSV file")
    ap.add_argument("--outdir", default="embedding_eval_out", help="Output directory")
    ap.add_argument("--n", type=int, default=5000, help="Sample size (default 5000)")
    ap.add_argument("--seed", type=int, default=0, help="Random seed")
    ap.add_argument("--batch-size", type=int, default=64, help="Embedding batch size")
    ap.add_argument("--dedup", action="store_true", help="Deduplicate by (tweet,en_text) before sampling")

    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    df = pd.read_csv(args.csv)

    required = ["tweet", "en_text"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise SystemExit(f"Missing required columns: {missing}. Found columns: {list(df.columns)}")

    # Basic clean
    df = df.dropna(subset=["tweet", "en_text"]).copy()
    df["tweet"] = df["tweet"].astype(str)
    df["en_text"] = df["en_text"].astype(str)
    df = df[(df["tweet"].str.len() > 0) & (df["en_text"].str.len() > 0)]

    if args.dedup:
        df = df.drop_duplicates(subset=["tweet", "en_text"]).copy()

    # Sample
    sample = stratified_sample(df, n=args.n, seed=args.seed)

    # Save sample used
    sample_path = os.path.join(args.outdir, "sampled_eval_rows.csv")
    sample.to_csv(sample_path, index=False)

    # Models to compare
    models = [
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        "sentence-transformers/all-MiniLM-L6-v2",
    ]

    results = []
    results_by_script = []

    for m in models:
        res = eval_model(sample, m, batch_size=args.batch_size, seed=args.seed)
        results.append(res)

        if "script" in sample.columns:
            for script_val, g in sample.groupby(sample["script"].astype(str)):
                if len(g) < 200:
                    # too small to be stable; still record but mark
                    pass
                r = eval_model(g.reset_index(drop=True), m, batch_size=args.batch_size, seed=args.seed)
                r["script"] = script_val
                results_by_script.append(r)

    # Write outputs
    summary_df = pd.DataFrame(results)
    summary_df.to_csv(os.path.join(args.outdir, "results_summary.csv"), index=False)

    by_script_df = pd.DataFrame(results_by_script)
    if len(by_script_df) > 0:
        by_script_df.to_csv(os.path.join(args.outdir, "results_by_script.csv"), index=False)

    print("\n=== DONE ===")
    print(f"Saved sample: {sample_path}")
    print(f"Saved results: {os.path.join(args.outdir, 'results_summary.csv')}")
    if len(by_script_df) > 0:
        print(f"Saved script breakdown: {os.path.join(args.outdir, 'results_by_script.csv')}")
    print("\nSummary:")
    print(summary_df)


if __name__ == "__main__":
    main()
