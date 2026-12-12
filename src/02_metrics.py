"""Figures 5-6 data: accuracy and weighted F1 per model and category (and overall);
Tables 4-5: 95% percentile bootstrap confidence intervals (1,000 resamples of
comments, seed 42). Metrics are computed with NumPy for speed; they equal
sklearn's accuracy_score and f1_score(average='weighted')."""
import numpy as np
import pandas as pd
from common import load, model_rows, scopes, ALL_MODELS, SEED, N_BOOT, save

LAB = {"Positive": 0, "Neutral": 1, "Negative": 2}


def acc_wf1(y, p):
    """Accuracy and support-weighted F1 for integer labels 0..2 (vectorised over rows)."""
    y, p = np.atleast_2d(y), np.atleast_2d(p)
    acc = (y == p).mean(1)
    wf1 = np.zeros(len(y))
    n = y.shape[1]
    for c in range(3):
        tp = ((y == c) & (p == c)).sum(1)
        sup = (y == c).sum(1)
        pred = (p == c).sum(1)
        denom = sup + pred
        f1 = np.divide(2 * tp, denom, out=np.zeros(len(y)), where=denom > 0)
        wf1 += f1 * sup / n
    return acc, wf1


df = load()
rows = []
for model in ALL_MODELS:
    d = model_rows(df, model)
    for scope, s in scopes(d):
        y = s.label.map(LAB).values
        p = s[f"{model}|pred"].map(LAB).values
        rng = np.random.default_rng(SEED)
        idx = rng.integers(0, len(y), (N_BOOT, len(y)))
        acc_b, f1_b = acc_wf1(y[idx], p[idx])
        acc, f1 = acc_wf1(y, p)
        rows.append({"model": model, "category": scope, "n": len(y),
                     "accuracy": acc[0], "acc_ci_low": np.percentile(acc_b, 2.5),
                     "acc_ci_high": np.percentile(acc_b, 97.5),
                     "weighted_f1": f1[0], "f1_ci_low": np.percentile(f1_b, 2.5),
                     "f1_ci_high": np.percentile(f1_b, 97.5)})
save(pd.DataFrame(rows), "metrics_accuracy_f1_with_ci.csv")
