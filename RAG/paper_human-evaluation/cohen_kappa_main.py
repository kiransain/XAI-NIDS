import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

NASIM_CSV = "nasim_human_eval_scored.csv"
KIRAN_CSV = "kiran_human_eval_scored.csv"
KEY_CSV = "human_eval_key.csv"

n_df = pd.read_csv(NASIM_CSV)
k_df = pd.read_csv(KIRAN_CSV)
key_df = pd.read_csv(KEY_CSV)

full = (
    n_df.merge(k_df, on="id", suffixes=("_nasim", "_kiran"))
    .merge(key_df, on="id")
)

print(f"=== Human vs. Gemini 3.8 Flash (n={len(full)}) ===")
pairs = [
    ("correctness_0_2_nasim", "correctness", "Nasim vs Gemini (Correctness)"),
    ("correctness_0_2_kiran", "correctness", "Kiran vs Gemini (Correctness)"),
    ("factual_grounding_0_2_nasim", "faithfulness", "Nasim vs Gemini (Grounding/Faith.)"),
    ("factual_grounding_0_2_kiran", "faithfulness", "Kiran vs Gemini (Grounding/Faith.)"),
    ("security_reasoning_0_2_nasim", "security_specificity", "Nasim vs Gemini (Sec. Reasoning)"),
    ("security_reasoning_0_2_kiran", "security_specificity", "Kiran vs Gemini (Sec. Reasoning)"),
]
for h_col, l_col, label in pairs:
    yh = full[h_col].astype(int).values
    yl = full[l_col].astype(int).values
    qwk = cohen_kappa_score(yh, yl, weights="quadratic")
    exact = np.mean(yh == yl) * 100
    within1 = np.mean(np.abs(yh - yl) <= 1) * 100
    print(f"{label:36s} | QWK: {qwk:.3f} | Exact: {exact:5.1f}% | Within ±1: {within1:5.1f}%")