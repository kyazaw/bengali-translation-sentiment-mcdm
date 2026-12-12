"""Figures 8-9: within-family consistency.

The reference label of each comment is the argmax of the equal-weight mean of
class probabilities of the models in the same family (5 transformers or 4
lexicon pipelines; ties broken in the order Positive, Negative, Neutral).
A model's consistency is the share of comments on which its label equals the
reference label. A leave-one-out variant (reference built without the model
being scored) is also reported as a robustness check.
"""
import numpy as np
import pandas as pd
from common import load, FAMILIES, CATEGORIES, save

ORDER = ["Positive", "Negative", "Neutral"]  # tie-break order


def reference(d, models):
    P = np.stack([np.mean([d[f"{m}|{c}"].values for m in models], axis=0) for c in ORDER], 1)
    return np.array(ORDER)[P.argmax(1)]


df = load()
rows = []
for fam, models in FAMILIES.items():
    d = df.dropna(subset=[f"{m}|pred" for m in models])
    ref = reference(d, models)
    for m in models:
        ref_loo = reference(d, [x for x in models if x != m])
        for c in CATEGORIES:
            k = (d.category == c).values
            p = d[f"{m}|pred"].values[k]
            rows.append({"family": fam, "model": m, "category": c,
                         "consistency": (p == ref[k]).mean(),
                         "consistency_rounded": round((p == ref[k]).mean(), 3),
                         "consistency_leave_one_out": (p == ref_loo[k]).mean()})
save(pd.DataFrame(rows), "consistency.csv")
