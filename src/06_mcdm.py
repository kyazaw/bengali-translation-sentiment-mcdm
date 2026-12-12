"""Tables 10-14: CRITIC weights, CRITIC-TOPSIS and CRITIC-COPRAS, computed
separately for each family (transformer / lexicon) and category.

Decision matrix per family x category: accuracy and weighted F1 (full
precision, computed on the comments for which every model of the family has an
output, i.e. 15,018 comments for the lexicon family), execution time (data/inputs/execution_times.csv,
cost criterion) and consistency rounded to three decimals as reported in
Figures 8-9 (from 03_consistency)."""
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from common import TABLES, FAMILIES, CATEGORIES, execution_times, load, save
from mcdm import CRITERIA, critic, topsis, copras, rank_desc


def decision_matrix(models, cat):
    d = load().dropna(subset=[f"{m}|pred" for m in models])
    d = d[d.category == cat]
    con = pd.read_csv(TABLES / "consistency.csv")
    t = execution_times()
    X = []
    for m in models:
        y, p = d.label.values, d[f"{m}|pred"].values
        X.append([accuracy_score(y, p), f1_score(y, p, average="weighted", zero_division=0),
                  t[(t.model == m) & (t.category == cat)].time_s.item(),
                  con[(con.model == m) & (con.category == cat)].consistency_rounded.item()])
    return np.array(X)


if __name__ == "__main__":
    W, T, C, DM = [], [], [], []
    for fam, models in FAMILIES.items():
        for cat in CATEGORIES:
            X = decision_matrix(models, cat)
            w = critic(X)
            W.append({"family": fam, "category": cat, **dict(zip(CRITERIA, w.round(4)))})
            tp, cp = topsis(X, w), copras(X, w)
            for i, m in enumerate(models):
                DM.append({"family": fam, "category": cat, "model": m, **dict(zip(CRITERIA, X[i]))})
            tp.insert(0, "model", models); tp.insert(0, "category", cat); tp.insert(0, "family", fam)
            tp["rank"] = rank_desc(tp.C)
            cp.insert(0, "model", models); cp.insert(0, "category", cat); cp.insert(0, "family", fam)
            cp["rank"] = rank_desc(cp.U)
            T.append(tp); C.append(cp)
    save(pd.DataFrame(DM), "decision_matrices.csv")
    save(pd.DataFrame(W), "table10_critic_weights.csv")
    T, C = pd.concat(T), pd.concat(C)
    save(T.round(4), "table11_topsis_all_categories.csv")
    save(C.round(4), "table13_copras_all_categories.csv")
    for df, name in [(T, "table12_topsis_ranks.csv"), (C, "table14_copras_ranks.csv")]:
        piv = df.pivot_table(index=["family", "model"], columns="category", values="rank", sort=False)[CATEGORIES].astype(int)
        save(piv.reset_index(), name)
