<<<<<<< HEAD
"""Figures 2-12 of the manuscript, drawn with the plotting code of the authors'
notebook SAv2_Visualization_Result.ipynb (same chart types, colours, layout and
labels). The only difference is the input: the notebook typed the numbers in by
hand; here every number is read from the tables written by the earlier steps
(02_metrics.py, 03_consistency.py, 07_sensitivity.py) and from the released data.

Figure 1 is the method flowchart (drawn separately).
Figure 2 uses the Cohen's kappa values in data/inputs/cohen_kappa.csv (these come
from the annotators' labels, which are not part of this release).

Style note: the published PDFs were produced in one notebook session, so Figure 3
and Figures 8-9 use matplotlib's default look and Figures 4-7 and 10-12 the
'seaborn-v0_8' look. This script keeps that split so the output matches the paper.
"""
=======
"""Figures 3-10: label distributions, accuracy / weighted F1, execution time,
consistency, and consistency versus accuracy. (Figure 1 is the method
flowchart; Figure 2, Cohen's kappa, needs annotator-level labels that are not
part of this release; Figures 11-12 are produced by 07_sensitivity.py.)"""
>>>>>>> e00823341c79dd55ed6ae7655595c6316a89a0c5
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
<<<<<<< HEAD
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch
from common import load, model_rows, TABLES, FIGURES, FAMILIES, CATEGORIES, CLASSES, ROOT, execution_times

# names as printed in the figures
FIG_NAME = {"BanglaBERT_BUET_NLP": "BanglaBERT_BUET"}
fn = lambda m: FIG_NAME.get(m, m)
TRANS = [fn(m) for m in FAMILIES["Transformer"]]
LEX = FAMILIES["Lexicon"]
CAT_LONG = {"Science & Health": "Science and Health"}          # Figures 4-12
CATS_LONG = [CAT_LONG.get(c, c) for c in CATEGORIES]
CATS_FIG3 = ["Entertainment", "Politics", "Religion", "Science", "Sports"]   # Figure 3 titles

df = load()
met = pd.read_csv(TABLES / "metrics_accuracy_f1_with_ci.csv")
con = pd.read_csv(TABLES / "consistency.csv")
sens = pd.read_csv(TABLES / "sensitivity_all_schemes.csv")
times = execution_times()
met["model"] = met["model"].map(fn)
con["model"] = con["model"].map(fn)
times["model"] = times["model"].map(fn)


def style(name):
    plt.rcdefaults()
    if name == "seaborn":
        plt.style.use("seaborn-v0_8")


def out(fig_or_none, name):
    plt.savefig(FIGURES / name, format="pdf", bbox_inches="tight")
    plt.close("all")
    print(f"  wrote results/figures/{name}")


# ---------------------------------------------------------------- Figure 2
style("default")
kap = pd.read_csv(ROOT / "data" / "inputs" / "cohen_kappa.csv", index_col=0, encoding="utf-8-sig")
cmap = LinearSegmentedColormap.from_list("pale_blue_gradient", ["#1e3a8a", "#c6dafc"], N=256)
plt.figure(figsize=(8, 6))
ax = sns.heatmap(kap, annot=True, fmt=".3f", cmap=cmap, vmin=0.750, vmax=1.000, linewidths=0.5,
                 linecolor="black", cbar_kws={"label": "Cohen's Kappa"})
for _, sp in ax.spines.items():
    sp.set_visible(True); sp.set_linewidth(1.5); sp.set_edgecolor("black")
plt.ylabel("Category", fontsize=12, labelpad=10); plt.yticks(rotation=90, va="center")
plt.xlabel("Comparison", fontsize=12, labelpad=10); plt.xticks(rotation=0)
plt.tight_layout()
out(None, "figure02_cohen_kappa.pdf")


# ---------------------------------------------------------- Figures 3 and 4
def shares(model_or_manual, cat):
    d = df[df.category == cat] if model_or_manual == "Manual" else model_rows(df, model_or_manual)
    d = d[d.category == cat]
    lab = d.label if model_or_manual == "Manual" else d[f"{model_or_manual}|pred"]
    return lab.value_counts().reindex(CLASSES).fillna(0).values, len(d)


def grouped_bar_chart(models, labels, cat_titles, filename):
    fig, axes = plt.subplots(2, 3, figsize=(18, 12), sharey=True)
    axes = axes.flatten()
    colors = ["#66c2a5", "#fc8d62", "#8da0cb"]
    rows = []
    for i, ax in enumerate(axes):
        if i < len(CATEGORIES):
            width, x = 0.25, np.arange(len(labels))
            P = []
            for m in models:
                cnt, n = shares(m, CATEGORIES[i])
                P.append(cnt / n * 100)
                rows += [{"category": CATEGORIES[i], "model": m, "class": c, "share": v / 100} for c, v in zip(CLASSES, cnt / n * 100)]
            P = np.array(P)
            ax.bar(x - width, P[:, 0], width, label="Positive", color=colors[0])
            ax.bar(x, P[:, 1], width, label="Neutral", color=colors[1])
            ax.bar(x + width, P[:, 2], width, label="Negative", color=colors[2])
            ax.set_title(cat_titles[i], fontsize=14, fontweight="bold")
            ax.set_xticks(x); ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=10)
            ax.set_ylim(0, 100); ax.grid(axis="y", linestyle="--", alpha=0.5)
        else:
            ax.axis("off")
    fig.supylabel("Percentage (%)", fontsize=16)
    fig.legend(["Positive", "Neutral", "Negative"], title="Sentiment Classes", loc="lower right",
               fontsize=12, bbox_to_anchor=(0.9, 0.15))
    plt.tight_layout()
    return pd.DataFrame(rows)


style("default")
t = grouped_bar_chart(["Manual"] + FAMILIES["Transformer"], ["Manual"] + TRANS, CATS_FIG3, None)
out(None, "figure03_label_distribution_transformer.pdf")
t.to_csv(TABLES / "figure03_label_distribution_transformer.csv", index=False, encoding="utf-8-sig")
style("seaborn")
t = grouped_bar_chart(["Manual"] + LEX, ["Manual"] + LEX, CATS_LONG, None)
out(None, "figure04_label_distribution_lexicon.pdf")
t.to_csv(TABLES / "figure04_label_distribution_lexicon.csv", index=False, encoding="utf-8-sig")


# ---------------------------------------------------------- Figures 5 and 6
def plot_dual_performance(models):
    fig, axes = plt.subplots(3, 2, figsize=(14, 12))
    axes = axes.flatten()
    bw = 0.35
    for i, cat in enumerate(CATS_LONG):
        ax = axes[i]
        sub = met[met.category == CATEGORIES[i]].set_index("model").reindex(models)
        idx = np.arange(len(models))
        r1 = ax.bar(idx, sub["accuracy"], bw, alpha=0.9, color="#E0550F", label="Accuracy")
        r2 = ax.bar(idx + bw, sub["weighted_f1"], bw, alpha=0.9, color="#1F77B4", label="Weighted F1-score")
        for rects in (r1, r2):
            for rect in rects:
                h = rect.get_height()
                ax.annotate("{:.3f}".format(h), xy=(rect.get_x() + rect.get_width() / 2, h), xytext=(0, 3),
                            textcoords="offset points", ha="center", va="bottom", fontsize=8, color="black")
        ax.set_title(cat, fontweight="bold", color="black")
        ax.set_xticks(idx + bw / 2); ax.set_xticklabels(models, rotation=20, ha="right", color="black")
        ax.set_ylim(0, 1.15); ax.grid(axis="y", linestyle="--", alpha=0.5)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    for j in range(len(CATEGORIES), len(axes)):
        fig.delaxes(axes[j])
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.02), frameon=True)
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.08, hspace=0.4)


style("seaborn")
plot_dual_performance(TRANS);  out(None, "figure05_accuracy_f1_transformer.pdf")
style("seaborn")
plot_dual_performance(LEX);    out(None, "figure06_accuracy_f1_lexicon.pdf")

# ---------------------------------------------------------------- Figure 7
style("seaborn")
models = TRANS + LEX
tm = times.groupby("model").time_s.mean().reindex(models)
colors = ["#89b3d9"] * len(TRANS) + ["#f5b088"] * len(LEX)
fig, ax = plt.subplots(figsize=(10, 5.5))
bars = ax.bar(models, tm.values, color=colors, width=0.7)
for b, v in zip(bars, tm.values):
    ax.text(b.get_x() + b.get_width() / 2., b.get_height(), f"{v:.3f}", ha="center", va="bottom", fontsize=10)
ax.set_title("Execution Time Comparison", fontsize=14, fontweight="bold", pad=15)
ax.set_xlabel("Model", fontsize=12); ax.set_ylabel("Time (Seconds)", fontsize=12); ax.set_ylim(0, 0.9)
plt.xticks(rotation=45, ha="right", fontsize=10)
ax.grid(axis="y", linestyle="-", alpha=0.3, linewidth=0.5); ax.set_axisbelow(True)
ax.legend(handles=[Patch(facecolor="#89b3d9", label="Transformer-based"), Patch(facecolor="#f5b088", label="Lexicon-based")],
          title="Model Type", loc="upper left", frameon=True)
plt.tight_layout()
out(None, "figure07_execution_time.pdf")

# ------------------------------------------------------------ Figures 8 and 9
plt.rcdefaults()
sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)
for models, title, fs, name in [(TRANS, "Consistency Heatmap: Transformer-based Models", (8, 4.7), "figure08_consistency_transformer.pdf"),
                                (LEX, "Consistency Heatmap: Lexicon-based Models", (8, 4.25), "figure09_consistency_lexicon.pdf")]:
    d = con[con.model.isin(models)].copy()
    d["Category"] = d.category.map(lambda c: CAT_LONG.get(c, c))
    piv = d.pivot(index="model", columns="Category", values="consistency_rounded").reindex(index=models, columns=CATS_LONG)
    piv.index.name = "Model"
    plt.figure(figsize=fs)
    sns.heatmap(piv, annot=True, fmt=".2f", cmap="RdYlGn", linewidths=.5)
    plt.title(title, fontweight="bold")
    plt.tight_layout()
    out(None, name)
sns.reset_orig()

# --------------------------------------------------------------- Figure 10
plt.rcdefaults()
sns.set_theme(style="ticks", context="notebook")
m = met[met.category != "All"].merge(con[["model", "category", "consistency"]], on=["model", "category"])
m["genre"] = m.category.map(lambda c: CAT_LONG.get(c, c).replace(" and Health", ""))
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for ax, models, ttl in [(axes[0], TRANS, "Transformers"), (axes[1], LEX, "Lexicon pipelines")]:
    d = m[m.model.isin(models)]
    sns.scatterplot(data=d, x="consistency", y="accuracy", hue="genre", style="model", style_order=models,
                    s=110, ax=ax, hue_order=["Entertainment", "Politics", "Religion", "Science", "Sports"], palette="tab10")
    ax.plot([0, 1], [0, 1], ls=":", color="gray")
    ax.set_title(f"{ttl}: consistency vs accuracy")
    ax.legend(fontsize=7, loc="upper left")
sns.despine()
plt.tight_layout()
plt.savefig(FIGURES / "figure10_consistency_vs_accuracy.pdf", bbox_inches="tight")
plt.savefig(FIGURES / "figure10_consistency_vs_accuracy.png", dpi=200, bbox_inches="tight")
plt.close("all"); sns.reset_orig()
print("  wrote results/figures/figure10_consistency_vs_accuracy.pdf/.png")

# ------------------------------------------------------------ Figures 11-12
SCEN = {"Equal": "Equal", "Acc 0.7": "Accuracy", "F1 0.7": "Performance", "Time 0.7": "Time", "No consistency": "No consistency"}
for fam, no in [("Transformer", 11), ("Lexicon", 12)]:
    style("seaborn")
    sns.set_palette("husl")
    d = sens[(sens.family == fam) & sens.scheme.isin(SCEN)].copy()
    d["scenario"] = d.scheme.map(SCEN)
    d["Category"] = d.category.map(lambda c: CAT_LONG.get(c, c))
    order = list(SCEN.values())
    cor = d.pivot(index="Category", columns="scenario", values="spearman_rho").reindex(index=CATS_LONG, columns=order)
    agr = d.pivot(index="Category", columns="scenario", values="agreement_ratio").reindex(index=CATS_LONG, columns=order)
    for p in (cor, agr):
        p.columns.name = "Weight Scenario"
    sfx = f"{fam} Models"
    fig, axes = plt.subplots(1, 2, figsize=(18, 6.6))
    sns.heatmap(cor, annot=True, fmt=".3f", cmap="RdYlBu_r", vmin=-1, vmax=1, ax=axes[0],
                cbar_kws={"label": "Spearman Rank Correlation", "shrink": 0.8}, linewidths=0.5, square=False)
    axes[0].set_title(f"TOPSIS vs COPRAS: Rank Correlation ({sfx})", fontsize=14, fontweight="bold", pad=20)
    axes[0].tick_params(axis="x", rotation=45); axes[0].tick_params(axis="y", rotation=0)
    sns.heatmap(agr, annot=True, fmt=".3f", cmap="RdYlGn", vmin=0, vmax=1, ax=axes[1],
                cbar_kws={"label": "Agreement Ratio", "shrink": 0.8}, linewidths=0.5, square=False)
    axes[1].set_title(f"TOPSIS vs COPRAS: Ranking Agreement ({sfx})", fontsize=14, fontweight="bold", pad=20)
    axes[1].tick_params(axis="x", rotation=45); axes[1].tick_params(axis="y", rotation=0)
    plt.suptitle(f"Multi-Criteria Decision Analysis Sensitivity for {sfx}", fontsize=16, fontweight="heavy")
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.subplots_adjust(wspace=0.35)
    out(None, f"figure{no:02d}_sensitivity_{fam.lower()}.pdf")
plt.rcdefaults()
=======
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
>>>>>>> e00823341c79dd55ed6ae7655595c6316a89a0c5
