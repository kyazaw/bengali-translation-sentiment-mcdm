"""Checks reported in the text of Section 4:
(a) Spearman correlation between consistency and accuracy across
    model-category pairs (rho = 0.91 transformers, -0.80 lexicon) and with the
    leave-one-out consistency (0.90, -0.81);
(b) BanglaBERT_Sagor: share of Neutral predictions in Science & Health and
    Religion, positives classified correctly in Politics, and overall accuracy
    under all six relabelings of its output (identity mapping is best, 0.615)."""
from itertools import permutations
import pandas as pd
from scipy.stats import spearmanr
from common import load, TABLES, FAMILIES, CLASSES, save

met = pd.read_csv(TABLES / "metrics_accuracy_f1_with_ci.csv")
con = pd.read_csv(TABLES / "consistency.csv")
m = con.merge(met[met.category != "All"], on=["model", "category"])
rows = []
for fam in FAMILIES:
    d = m[m.family == fam]
    rows.append({"family": fam, "pairs": len(d),
                 "rho_consistency_accuracy": round(spearmanr(d.consistency, d.accuracy).statistic, 2),
                 "rho_leave_one_out": round(spearmanr(d.consistency_leave_one_out, d.accuracy).statistic, 2)})
save(pd.DataFrame(rows), "check_consistency_vs_accuracy.csv")

df = load()
p = df["BanglaBERT_Sagor|pred"]
rows = []
for cat in ["Science & Health", "Religion"]:
    k = df.category == cat
    rows.append({"check": f"Sagor Neutral share, {cat}", "value": round(100 * (p[k] == "Neutral").mean(), 1)})
    rows.append({"check": f"Manual Positive share, {cat}", "value": round(100 * (df.label[k] == "Positive").mean(), 1)})
k = (df.category == "Politics") & (df.label == "Positive")
rows.append({"check": "Politics positives (manual)", "value": int(k.sum())})
rows.append({"check": "Politics positives classified Positive by Sagor", "value": int((p[k] == "Positive").sum())})
for perm in permutations(CLASSES):
    mapping = dict(zip(CLASSES, perm))
    rows.append({"check": "Sagor overall accuracy with relabeling " +
                 ", ".join(f"{a}->{b}" for a, b in mapping.items()),
                 "value": round((p.map(mapping) == df.label).mean(), 4)})
save(pd.DataFrame(rows), "check_sagor.csv")
