"""Figures 11-12 and Table 15: sensitivity of the TOPSIS/COPRAS rankings to the
weights. Five schemes (equal; accuracy 0.7; F1 0.7; time 0.7 - others 0.1 each;
CRITIC recomputed without consistency) plus a check without execution time
(CRITIC on the remaining three criteria). For each family x category x scheme
the script reports both rankings, their Spearman correlation and the agreement
ratio (share of models with the same rank under both methods)."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from common import FAMILIES, CATEGORIES, FIGURES, save
from mcdm import BENEFIT, critic, topsis, copras, rank_desc

mcdm06 = __import__("06_mcdm")

SCHEMES = {"Equal": [0.25, 0.25, 0.25, 0.25], "Acc 0.7": [0.7, 0.1, 0.1, 0.1],
           "F1 0.7": [0.1, 0.7, 0.1, 0.1], "Time 0.7": [0.1, 0.1, 0.7, 0.1],
           "No consistency": [0, 1, 2], "No time": [0, 1, 3]}
SHORT = {"BanglaBERT_BUET_NLP": "BUET", "BanglaBERT_Kowsher": "Kowsher", "BanglaBERT_Sagor": "Sagor",
         "mBERT": "mBERT", "XLM-R": "XLM-R", "VADER_Auto": "V_Auto", "VADER_Manual": "V_Manual",
         "TextBlob_Auto": "TB_Auto", "TextBlob_Manual": "TB_Manual"}

rows, first = [], []
for fam, models in FAMILIES.items():
    for cat in CATEGORIES:
        X = mcdm06.decision_matrix(models, cat)
        w0 = critic(X)
        r0t, r0c = rank_desc(topsis(X, w0).C), rank_desc(copras(X, w0).U)
        b = lambda rt, rc: SHORT[models[rt.argmin()]] if rt.argmin() == rc.argmin() else \
            f"{SHORT[models[rt.argmin()]]}/{SHORT[models[rc.argmin()]]}"
        rec = {"family": fam, "category": cat, "Baseline (CRITIC)": b(r0t, r0c)}
        for name, spec in SCHEMES.items():
            if name in ("No consistency", "No time"):
                cols = spec
                Xs, ben = X[:, cols], BENEFIT[cols]
                w = critic(Xs, ben)
            else:
                Xs, ben, w = X, BENEFIT, np.array(spec)
            rt, rc = rank_desc(topsis(Xs, w, ben).C), rank_desc(copras(Xs, w, ben).U)
            rho = spearmanr(rt, rc).statistic
            rows.append({"family": fam, "category": cat, "scheme": name,
                         "weights": "; ".join(f"{x:.4f}" for x in w),
                         "topsis_ranks": " ".join(map(str, rt)), "copras_ranks": " ".join(map(str, rc)),
                         "spearman_rho": round(float(rho), 3), "agreement_ratio": round(float((rt == rc).mean()), 3),
                         "same_first_as_baseline_topsis": rt.argmin() == r0t.argmin(),
                         "same_first_as_baseline_copras": rc.argmin() == r0c.argmin()})
            rec[name] = b(rt, rc)
        first.append(rec)
sens = pd.DataFrame(rows)
save(sens, "sensitivity_all_schemes.csv")
save(pd.DataFrame(first), "table15_first_ranked.csv")

five = sens[sens.scheme != "No time"]
summary = five.groupby("family")[["same_first_as_baseline_topsis", "same_first_as_baseline_copras"]].sum()
summary["cells"] = five.groupby("family").size()
save(summary.reset_index(), "sensitivity_summary_counts.csv")

# Figures 11-12 (heatmaps) are drawn from sensitivity_all_schemes.csv by 08_figures.py
