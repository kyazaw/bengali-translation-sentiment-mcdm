"""Compare the regenerated results with the values printed in the manuscript.
Run after src/run_all.py:  python tests/verify_against_paper.py
Exit code 0 means every check passed."""
import sys
from pathlib import Path
import pandas as pd

T = Path(__file__).resolve().parents[1] / "results" / "tables"
fails = []


def check(name, got, want, tol=0.0005):
    ok = abs(float(got) - float(want)) <= tol
    if not ok:
        fails.append(f"{name}: got {got}, paper {want}")


# Table 3
t3 = pd.read_csv(T / "table03_dataset_composition.csv").set_index("Category")
for cat, n, pos, neu, neg in [("Entertainment", 2607, 2170, 139, 298), ("Politics", 4873, 2958, 882, 1033),
                              ("Total", 15019, 11496, 1525, 1998)]:
    check(f"T3 {cat} n", t3.loc[cat, "Comments"], n, 0)
    check(f"T3 {cat} pos", t3.loc[cat, "Positive"], pos, 0)
    check(f"T3 {cat} neu", t3.loc[cat, "Neutral"], neu, 0)
    check(f"T3 {cat} neg", t3.loc[cat, "Negative"], neg, 0)

# Tables 4-5 (point estimates; CI bounds within Monte Carlo tolerance)
m = pd.read_csv(T / "metrics_accuracy_f1_with_ci.csv").set_index(["model", "category"])
for (mod, cat), acc, lo, hi, f1 in [
        (("BanglaBERT_BUET_NLP", "Entertainment"), 0.919, 0.909, 0.929, 0.919),
        (("BanglaBERT_BUET_NLP", "Politics"), 0.786, 0.774, 0.797, 0.763),
        (("BanglaBERT_Sagor", "Science & Health"), 0.151, 0.137, 0.164, 0.256),
        (("XLM-R", "Sports"), 0.757, 0.739, 0.774, 0.695),
        (("VADER_Auto", "Politics"), 0.509, 0.495, 0.522, 0.534),
        (("VADER_Manual", "Religion"), 0.471, 0.451, 0.490, 0.617),
        (("TextBlob_Manual", "Religion"), 0.058, 0.048, 0.067, 0.068)]:
    r = m.loc[(mod, cat)]
    check(f"T4 {mod} {cat} acc", round(r.accuracy, 3), acc)
    check(f"T5 {mod} {cat} F1", round(r.weighted_f1, 3), f1)
    check(f"T4 {mod} {cat} CI low", r.acc_ci_low, lo, 0.004)
    check(f"T4 {mod} {cat} CI high", r.acc_ci_high, hi, 0.004)
for mod, acc in [("BanglaBERT_BUET_NLP", 0.880), ("BanglaBERT_Kowsher", 0.855), ("XLM-R", 0.848),
                 ("mBERT", 0.827), ("BanglaBERT_Sagor", 0.615), ("VADER_Manual", 0.547), ("VADER_Auto", 0.339)]:
    check(f"overall acc {mod}", round(m.loc[(mod, "All")].accuracy, 3), acc)

# Table 6 (selected Holm p-values)
mc = pd.read_csv(T / "table06_mcnemar.csv")
p = lambda a, b, s: round(mc[(mc.model_1 == a) & (mc.model_2 == b) & (mc.scope == s)].p_holm.item(), 3)
for a, b, s, want in [("TextBlob_Manual", "TextBlob_Auto", "All", 0.965), ("TextBlob_Manual", "TextBlob_Auto", "Politics", 0.015),
                      ("TextBlob_Manual", "TextBlob_Auto", "Sports", 0.012), ("BanglaBERT_BUET_NLP", "BanglaBERT_Kowsher", "Entertainment", 0.586),
                      ("BanglaBERT_BUET_NLP", "mBERT", "Religion", 0.013), ("BanglaBERT_BUET_NLP", "XLM-R", "Religion", 0.222),
                      ("BanglaBERT_Kowsher", "mBERT", "Sports", 0.272), ("BanglaBERT_Kowsher", "XLM-R", "All", 0.004),
                      ("BanglaBERT_Kowsher", "XLM-R", "Religion", 0.038)]:
    check(f"T6 {a} vs {b} {s}", p(a, b, s), want)

# Table 7
fr = pd.read_csv(T / "table07_friedman_nemenyi.csv").set_index(["family", "metric"])
for key, chi2, pv, W in [(("Transformer", "accuracy"), 10.72, 0.030, 0.536), (("Transformer", "weighted_f1"), 12.64, 0.013, 0.632),
                         (("Transformer", "consistency"), 10.00, 0.040, 0.500), (("Lexicon", "accuracy"), 14.04, 0.003, 0.936),
                         (("Lexicon", "weighted_f1"), 13.56, 0.004, 0.904), (("Lexicon", "consistency"), 12.12, 0.007, 0.808)]:
    check(f"T7 {key} chi2", fr.loc[key].chi2, chi2, 0.005)
    check(f"T7 {key} p", fr.loc[key].p, pv)
    check(f"T7 {key} W", fr.loc[key].kendall_W, W)

# Table 8
t8 = pd.read_csv(T / "table08_translation_effect.csv").set_index(["tool", "category"])
for key, dis, fl in [(("VADER", "All"), 34.6, 2.3), (("VADER", "Entertainment"), 59.3, 1.6), (("VADER", "Politics"), 37.7, 4.7),
                     (("TextBlob", "All"), 28.4, 1.5), (("TextBlob", "Sports"), 14.6, 2.5), (("TextBlob", "Science & Health"), 3.7, 0.3)]:
    check(f"T8 {key} disagreement", t8.loc[key].label_disagreement_pct, dis, 0.05)
    check(f"T8 {key} flips", t8.loc[key].pos_neg_flips_pct, fl, 0.05)

# Table 10
w = pd.read_csv(T / "table10_critic_weights.csv").set_index(["family", "category"])
paper10 = {("Transformer", "Entertainment"): [0.1858, 0.1435, 0.4360, 0.2347], ("Transformer", "Politics"): [0.1474, 0.1597, 0.4136, 0.2793],
           ("Transformer", "Religion"): [0.1705, 0.1627, 0.4963, 0.1704], ("Transformer", "Science & Health"): [0.1678, 0.1670, 0.4945, 0.1708],
           ("Transformer", "Sports"): [0.1871, 0.2388, 0.1936, 0.3805], ("Lexicon", "Entertainment"): [0.2190, 0.2029, 0.1724, 0.4056],
           ("Lexicon", "Politics"): [0.1775, 0.1701, 0.1803, 0.4721], ("Lexicon", "Religion"): [0.2109, 0.2088, 0.1829, 0.3974],
           ("Lexicon", "Science & Health"): [0.1643, 0.1652, 0.1769, 0.4936], ("Lexicon", "Sports"): [0.1929, 0.1917, 0.1681, 0.4472]}
for key, vals in paper10.items():
    for got, want in zip(w.loc[key].values, vals):
        check(f"T10 {key}", got, want, 0.00005)

# Tables 11-14 (Entertainment scores and all ranks)
tp = pd.read_csv(T / "table11_topsis_all_categories.csv")
cp = pd.read_csv(T / "table13_copras_all_categories.csv")
for mod, c in [("BanglaBERT_BUET_NLP", 0.932), ("BanglaBERT_Kowsher", 0.981), ("mBERT", 0.606), ("XLM-R", 0.305),
               ("VADER_Auto", 0.537), ("VADER_Manual", 0.527), ("TextBlob_Auto", 0.470), ("TextBlob_Manual", 0.114)]:
    check(f"T11 {mod}", tp[(tp.model == mod) & (tp.category == "Entertainment")].C.item(), c)
for mod, u in [("BanglaBERT_BUET_NLP", 0.990), ("BanglaBERT_Sagor", 0.828), ("mBERT", 0.943), ("XLM-R", 0.898),
               ("VADER_Manual", 0.977), ("TextBlob_Auto", 0.713), ("TextBlob_Manual", 0.431)]:
    check(f"T13 {mod}", cp[(cp.model == mod) & (cp.category == "Entertainment")].U.item(), u, 0.0006)
cats = ["Entertainment", "Politics", "Religion", "Science & Health", "Sports"]
ranks12 = {"BanglaBERT_BUET_NLP": [2, 1, 2, 2, 1], "BanglaBERT_Sagor": [5, 5, 5, 5, 4], "BanglaBERT_Kowsher": [1, 2, 1, 1, 2],
           "mBERT": [3, 3, 3, 3, 3], "XLM-R": [4, 4, 4, 4, 5], "VADER_Auto": [1, 1, 2, 2, 1], "VADER_Manual": [2, 2, 1, 1, 2],
           "TextBlob_Auto": [3, 3, 3, 3, 3], "TextBlob_Manual": [4, 4, 4, 4, 4]}
ranks14 = {**ranks12, "mBERT": [3, 4, 3, 3, 3], "XLM-R": [4, 3, 4, 4, 5], "TextBlob_Auto": [3, 3, 3, 4, 3],
           "TextBlob_Manual": [4, 4, 4, 3, 4]}
for df_, ranks, nm in [(tp, ranks12, "T12"), (cp, ranks14, "T14")]:
    for mod, rs in ranks.items():
        for cat, r in zip(cats, rs):
            check(f"{nm} {mod} {cat}", df_[(df_.model == mod) & (df_.category == cat)]["rank"].item(), r, 0)

# Table 15 and sensitivity counts
t15 = pd.read_csv(T / "table15_first_ranked.csv").set_index(["family", "category"])
for key, col, want in [(("Transformer", "Entertainment"), "No time", "mBERT/BUET"), (("Transformer", "Politics"), "Time 0.7", "Kowsher/BUET"),
                       (("Lexicon", "Politics"), "No time", "TB_Auto/V_Auto"), (("Lexicon", "Entertainment"), "No consistency", "V_Manual"),
                       (("Lexicon", "Religion"), "Time 0.7", "V_Auto")]:
    if t15.loc[key, col] != want:
        fails.append(f"T15 {key} {col}: got {t15.loc[key, col]}, paper {want}")
sc = pd.read_csv(T / "sensitivity_summary_counts.csv").set_index("family")
check("sens transformer TOPSIS", sc.loc["Transformer"].same_first_as_baseline_topsis, 21, 0)
check("sens transformer COPRAS", sc.loc["Transformer"].same_first_as_baseline_copras, 22, 0)
check("sens lexicon TOPSIS", sc.loc["Lexicon"].same_first_as_baseline_topsis, 16, 0)
check("sens lexicon COPRAS", sc.loc["Lexicon"].same_first_as_baseline_copras, 16, 0)

# Text checks
ca = pd.read_csv(T / "check_consistency_vs_accuracy.csv").set_index("family")
check("rho transformer", ca.loc["Transformer"].rho_consistency_accuracy, 0.91)
check("rho lexicon", ca.loc["Lexicon"].rho_consistency_accuracy, -0.80)
check("rho LOO transformer", ca.loc["Transformer"].rho_leave_one_out, 0.90)
check("rho LOO lexicon", ca.loc["Lexicon"].rho_leave_one_out, -0.81)

if fails:
    print(f"{len(fails)} check(s) differ from the manuscript:")
    print("\n".join("  " + f for f in fails))
    sys.exit(1)
print("All checks match the manuscript.")
