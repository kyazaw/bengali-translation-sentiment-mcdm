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

<<<<<<< HEAD
# Figures 11-12 (heatmaps) are drawn from sensitivity_all_schemes.csv by 08_figures.py
=======
# Figures 11-12: Spearman rho and agreement ratio per category and scheme
schemes5 = [s for s in SCHEMES if s != "No time"]
for fam, fig_no in [("Transformer", 11), ("Lexicon", 12)]:
    d = five[five.family == fam]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for ax, metric, title in [(axes[0], "spearman_rho", "Spearman correlation (TOPSIS vs COPRAS)"),
                              (axes[1], "agreement_ratio", "Agreement ratio")]:
        x = np.arange(len(CATEGORIES))
        width = 0.16
        for i, s in enumerate(schemes5):
            vals = [d[(d.category == c) & (d.scheme == s)][metric].item() for c in CATEGORIES]
            ax.bar(x + (i - 2) * width, vals, width, label=s)
        ax.set_xticks(x, CATEGORIES, rotation=15)
        ax.set_title(title)
        ax.set_ylim(0, 1.05)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, frameon=False)
    fig.suptitle(f"Sensitivity analysis ({fam.lower()} models)")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(FIGURES / f"figure{fig_no:02d}_sensitivity_{fam.lower()}.pdf")
    plt.close(fig)
    print(f"  wrote results/figures/figure{fig_no:02d}_sensitivity_{fam.lower()}.pdf")
>>>>>>> e00823341c79dd55ed6ae7655595c6316a89a0c5
