import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr, wilcoxon
from paper_holm import holm

# ----------------------------
# CONFIG
# ----------------------------
JUDGE_CSV = "paper_judge_scores.csv"
IR_CSV = "paper_ir_metrics_detailed.csv"
ALPHA = 0.05
METRICS = [
    "faithfulness", "correctness", "answer_relevancy", "security_specificity",
    "context_utilization_score", "hallucinated_security_reasoning",
]
CONTEXT_METRICS = {"faithfulness", "context_utilization_score"}
PAIRS = [("bm25", "vector"), ("bm25", "none"), ("vector", "none")]


def rank_biserial(d):
    """Effect size for paired data: -1 .. +1, 0 = no effect."""
    d = d[d != 0]
    if len(d) == 0:
        return 0.0
    r = rankdata(np.abs(d))
    return (r[d > 0].sum() - r[d < 0].sum()) / r.sum()


def bootstrap_ci(d, n_boot=10000, seed=42):
    """95% non-parametric bootstrap CI for the mean paired difference."""
    if len(d) == 0:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    boot_means = rng.choice(d, size=(n_boot, len(d)), replace=True).mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return float(lo), float(hi)


def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < ALPHA else "ns"


j = pd.read_csv(JUDGE_CSV)
wide = {m: j.pivot(index="query_id", columns="engine", values=m) for m in METRICS}

# ---- 1. Paired Wilcoxon signed-rank test + 95% Bootstrap CI + Holm-Bonferroni ----
rows = []
for a, b in PAIRS:
    pair_rows = []
    for m in METRICS:
        if b == "none" and m in CONTEXT_METRICS:
            continue
        d = (wide[m][a] - wide[m][b]).dropna().values
        p = 1.0 if (d == 0).all() else wilcoxon(d).pvalue
        ci_lo, ci_hi = bootstrap_ci(d)
        pair_rows.append({
            "comparison": f"{a} vs {b}",
            "metric": m,
            "n": len(d),
            "mean_diff": d.mean(),
            "ci_95_low": ci_lo,
            "ci_95_high": ci_hi,
            "effect_size": rank_biserial(d),
            "p_raw": p,
        })
    adj = holm([r["p_raw"] for r in pair_rows])
    for r, ap in zip(pair_rows, adj):
        r["p_holm"] = ap
        r["sig_holm"] = stars(ap)
    rows += pair_rows

wil = pd.DataFrame(rows).round(4)
wil.to_csv("significance_wilcoxon.csv", index=False)
print("=== Paired Wilcoxon + 95% Bootstrap CI ===")
print(wil.to_string(index=False))

# ---- 2. Category Breakdown (Mean + 95% Bootstrap CI per engine & category) ----
if "category" in j.columns:
    cat_rows = []
    for (cat, eng), grp in j.groupby(["category", "engine"]):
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
    print("\nSaved category_summary_ci.csv")

# ---- 3. Spearman correlation: nDCG@3 vs judge score, per engine, Holm-corrected ----
ir = pd.read_csv(IR_CSV)
ir = ir[ir["engine"].isin(["bm25", "vector"])].pivot(index="query_id", columns="engine", values="ndcg@3")
rows = []
for e in ["bm25", "vector"]:
    for m in ["correctness", "faithfulness", "context_utilization_score"]:
        x, y = ir[e], wide[m][e]
        rho, p = spearmanr(x, y)
        rows.append({"engine": e, "judge_metric": m, "n": len(x), "spearman_rho": rho, "p_raw": p})
adj = holm([r["p_raw"] for r in rows])
for r, ap in zip(rows, adj):
    r["p_holm"] = ap
    r["sig_holm"] = stars(ap)
sp = pd.DataFrame(rows).round(4)
sp.to_csv("significance_spearman.csv", index=False)
print("\n=== Spearman correlation: nDCG@3 vs judge score ===")
print(sp.to_string(index=False))