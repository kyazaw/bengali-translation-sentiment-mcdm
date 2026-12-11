"""Figures 3-10: label distributions, accuracy / weighted F1, execution time,
consistency, and consistency versus accuracy. (Figure 1 is the method
flowchart; Figure 2, Cohen's kappa, needs annotator-level labels that are not
part of this release; Figures 11-12 are produced by 07_sensitivity.py.)"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import load, model_rows, TABLES, FIGURES, FAMILIES, CATEGORIES, CLASSES, execution_times

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
COL = {"Positive": "#3a7d44", "Neutral": "#9e9e9e", "Negative": "#c0392b"}
df = load()
met = pd.read_csv(TABLES / "metrics_accuracy_f1_with_ci.csv")
con = pd.read_csv(TABLES / "consistency.csv")
times = execution_times()


def savefig(fig, name):
    fig.tight_layout(rect=(0, 0.07, 1, 1) if fig.legends else None)
    fig.savefig(FIGURES / name)
    plt.close(fig)
    print(f"  wrote results/figures/{name}")


# Figures 3-4: predicted label shares per model and category (with manual labels)
for fam, no in [("Transformer", 3), ("Lexicon", 4)]:
    models = ["Manual labels"] + FAMILIES[fam]
    fig, axes = plt.subplots(1, 5, figsize=(14, 3.8), sharey=True)
    rows = []
    for ax, cat in zip(axes, CATEGORIES):
        left = np.zeros(len(models))
        shares = []
        for m in models:
            d = df[df.category == cat] if m == "Manual labels" else model_rows(df, m)[lambda x: x.category == cat]
            s = (d.label if m == "Manual labels" else d[f"{m}|pred"]).value_counts(normalize=True)
            shares.append([s.get(c, 0) for c in CLASSES])
            rows += [{"family": fam, "category": cat, "model": m, "class": c, "share": s.get(c, 0)} for c in CLASSES]
        shares = np.array(shares)
        for j, c in enumerate(CLASSES):
            ax.barh(models, shares[:, j], left=left, color=COL[c], label=c)
            left += shares[:, j]
        ax.set_title(cat)
        ax.set_xlim(0, 1)
        ax.invert_yaxis() if cat == CATEGORIES[0] else None
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False)
    fig.subplots_adjust(bottom=0.2)
    savefig(fig, f"figure{no:02d}_label_distribution_{fam.lower()}.pdf")
    pd.DataFrame(rows).to_csv(TABLES / f"figure{no:02d}_label_distribution_{fam.lower()}.csv", index=False, encoding="utf-8-sig")

# Figures 5-6: accuracy and weighted F1
for fam, no in [("Transformer", 5), ("Lexicon", 6)]:
    models = FAMILIES[fam]
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
    for ax, metric, title in [(axes[0], "accuracy", "Accuracy"), (axes[1], "weighted_f1", "Weighted F1-score")]:
        x = np.arange(len(CATEGORIES))
        w = 0.8 / len(models)
        for i, m in enumerate(models):
            v = [met[(met.model == m) & (met.category == c)][metric].item() for c in CATEGORIES]
            ax.bar(x + (i - (len(models) - 1) / 2) * w, v, w, label=m)
        ax.set_xticks(x, CATEGORIES, rotation=15)
        ax.set_ylim(0, 1)
        ax.set_title(title)
    axes[0].legend(fontsize=7)
    savefig(fig, f"figure{no:02d}_accuracy_f1_{fam.lower()}.pdf")

# Figure 7: execution time
fig, ax = plt.subplots(figsize=(10, 3.8))
models = FAMILIES["Transformer"] + FAMILIES["Lexicon"]
x = np.arange(len(CATEGORIES))
w = 0.8 / len(models)
for i, m in enumerate(models):
    v = [times[(times.model == m) & (times.category == c)].time_s.item() for c in CATEGORIES]
    ax.bar(x + (i - (len(models) - 1) / 2) * w, v, w, label=m)
ax.set_xticks(x, CATEGORIES)
ax.set_ylabel("Execution time per comment (s)")
ax.legend(fontsize=7, ncol=3)
savefig(fig, "figure07_execution_time.pdf")

# Figures 8-9: consistency heatmaps
for fam, no in [("Transformer", 8), ("Lexicon", 9)]:
    models = FAMILIES[fam]
    M = np.array([[con[(con.model == m) & (con.category == c)].consistency_rounded.item() for c in CATEGORIES]
                  for m in models])
    fig, ax = plt.subplots(figsize=(8, 0.6 * len(models) + 1.2))
    im = ax.imshow(M, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(CATEGORIES)), CATEGORIES)
    ax.set_yticks(range(len(models)), models)
    for i in range(len(models)):
        for j in range(len(CATEGORIES)):
            ax.text(j, i, f"{M[i, j]:.3f}", ha="center", va="center", color="white" if M[i, j] > 0.6 else "black")
    fig.colorbar(im, ax=ax, label="Consistency")
    savefig(fig, f"figure{no:02d}_consistency_{fam.lower()}.pdf")

# Figure 10: consistency versus accuracy
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
for ax, fam in zip(axes, FAMILIES):
    for m in FAMILIES[fam]:
        a = [met[(met.model == m) & (met.category == c)].accuracy.item() for c in CATEGORIES]
        k = [con[(con.model == m) & (con.category == c)].consistency.item() for c in CATEGORIES]
        ax.scatter(a, k, label=m, s=30)
    ax.set_xlabel("Accuracy")
    ax.set_ylabel("Consistency")
    ax.set_title(f"{fam}-based models")
    ax.legend(fontsize=7)
savefig(fig, "figure10_consistency_vs_accuracy.pdf")
fig = None
