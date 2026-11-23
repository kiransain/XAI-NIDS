import numpy as np
import pandas as pd
from experiment_set import EXPERIMENT_SET

JUDGE_CSV = "paper_judge_scores.csv"
METRICS = [
    "faithfulness", "correctness", "answer_relevancy", "security_specificity",
    "context_utilization_score", "hallucinated_security_reasoning",
]

def map_functional_category(item):
    cat = str(item.get("category", "")).lower()
    sid = str(item.get("sample_id") or "").strip().lower()
    if cat in {"control", "retrieval_adjacent"}:
        return "other (no KB answer)"
    elif cat == "retrieval" or sid in {"", "null", "none"}:
        return "knowledge-base"
    else:
        return "SHAP/LIME interpretation"

def bootstrap_ci(d, n_boot=10000, seed=42):
    rng = np.random.default_rng(seed)
    boot_means = rng.choice(d, size=(n_boot, len(d)), replace=True).mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return float(lo), float(hi)

meta = pd.DataFrame([
    {
        "query_id": item["id"],
        "raw_category": item.get("category", ""),
        "category": map_functional_category(item),
    }
    for item in EXPERIMENT_SET
]).drop_duplicates(subset=["query_id"])

j = pd.read_csv(JUDGE_CSV).merge(meta, on="query_id", how="left")

# Sanity check: prints SHAP/LIME interpretation: 29, knowledge-base: 17, other (no KB answer): 7
print("Query counts per functional category:")
print(j.groupby("category", dropna=False)["query_id"].nunique())

cat_rows = []
for (cat, eng), grp in j.groupby(["category", "engine"], dropna=False):
    for m in METRICS:
        vals = grp[m].dropna().values
        lo, hi = bootstrap_ci(vals)
        cat_rows.append({
            "category": cat,
            "engine": eng,
            "metric": m,
            "n": len(vals),
            "mean": vals.mean(),
            "ci_95_low": lo,
            "ci_95_high": hi,
        })

cat_df = pd.DataFrame(cat_rows).round(4)
cat_df.to_csv("category_summary_ci.csv", index=False)
print("\n=== Category Summary (Correctness & Security Specificity) ===")
print(cat_df[cat_df["metric"].isin(["correctness", "security_specificity"])].to_string(index=False))