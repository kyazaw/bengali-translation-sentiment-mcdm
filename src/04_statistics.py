"""Table 6: exact McNemar tests on paired correctness (Holm-adjusted within each
scope, i.e. within each column of the table).
Table 7: Friedman tests across the five categories (blocks) with Nemenyi
post-hoc comparisons and Kendall's W."""
from itertools import combinations
import numpy as np
import pandas as pd
from scipy.stats import binomtest, friedmanchisquare, rankdata, studentized_range
from common import load, scopes, holm, TABLES, FAMILIES, CATEGORIES, save

PAIRS = [("VADER_Manual", "VADER_Auto"), ("TextBlob_Manual", "TextBlob_Auto"),
         ("BanglaBERT_BUET_NLP", "BanglaBERT_Kowsher"), ("BanglaBERT_BUET_NLP", "mBERT"),
         ("BanglaBERT_BUET_NLP", "XLM-R"), ("BanglaBERT_BUET_NLP", "BanglaBERT_Sagor"),
         ("BanglaBERT_Kowsher", "mBERT"), ("BanglaBERT_Kowsher", "XLM-R"),
         ("BanglaBERT_BUET_NLP", "VADER_Manual"), ("BanglaBERT_Kowsher", "VADER_Manual")]


def mcnemar_exact(a_ok, b_ok):
    b = int((a_ok & ~b_ok).sum())  # only first correct
    c = int((~a_ok & b_ok).sum())  # only second correct
    p = 1.0 if b + c == 0 else binomtest(b, b + c, 0.5).pvalue
    return b, c, p


df = load(common_rows=True)  # paired tests need the same comments for both models
rows = []
for scope, s in scopes(df):
    res = []
    for a, b in PAIRS:
        a_ok = (s[f"{a}|pred"] == s.label).values
        b_ok = (s[f"{b}|pred"] == s.label).values
        n01, n10, p = mcnemar_exact(a_ok, b_ok)
        res.append({"scope": scope, "model_1": a, "model_2": b, "n": len(s),
                    "acc_1": a_ok.mean(), "acc_2": b_ok.mean(),
                    "only_1_correct": n01, "only_2_correct": n10, "p_raw": p,
                    "higher": "model_1" if a_ok.mean() > b_ok.mean() else "model_2"})
    adj = holm([r["p_raw"] for r in res])
    for r, pa in zip(res, adj):
        r["p_holm"] = pa
    rows += res
save(pd.DataFrame(rows), "table06_mcnemar.csv")


def nemenyi(R_mean, k, n):
    se = np.sqrt(k * (k + 1) / (6.0 * n))
    out = {}
    for i, j in combinations(range(k), 2):
        q = abs(R_mean[i] - R_mean[j]) / se
        out[(i, j)] = float(studentized_range.sf(q * np.sqrt(2), k, np.inf))
    return out


met = pd.read_csv(TABLES / "metrics_accuracy_f1_with_ci.csv")
con = pd.read_csv(TABLES / "consistency.csv")
rows = []
for fam, models in FAMILIES.items():
    for metric in ["accuracy", "weighted_f1", "consistency"]:
        src = con if metric == "consistency" else met
        M = np.array([[src[(src.model == m) & (src.category == c)][metric].item() for m in models]
                      for c in CATEGORIES])  # blocks x treatments
        chi2, p = friedmanchisquare(*M.T)
        n, k = M.shape
        W = chi2 / (n * (k - 1))
        ranks = np.array([rankdata(-row) for row in M])  # rank 1 = best
        Rm = ranks.mean(0)
        sig = [f"{models[i] if Rm[i] < Rm[j] else models[j]} > {models[j] if Rm[i] < Rm[j] else models[i]} (p={pv:.3f})"
               for (i, j), pv in nemenyi(Rm, k, n).items() if pv < 0.05]
        rows.append({"family": fam, "metric": metric, "chi2": round(chi2, 2), "p": round(p, 3),
                     "kendall_W": round(W, 3), "mean_ranks": "; ".join(f"{m}={r:.1f}" for m, r in zip(models, Rm)),
                     "significant_nemenyi_pairs": "; ".join(sig) or "none"})
save(pd.DataFrame(rows), "table07_friedman_nemenyi.csv")
