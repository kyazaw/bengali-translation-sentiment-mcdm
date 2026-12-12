"""Table 3: dataset composition; plus duplicate-comment counts (data note)."""
import pandas as pd
from common import load, CATEGORIES, CLASSES, save

df = load()
rows = []
for c in CATEGORIES + ["Total"]:
    d = df if c == "Total" else df[df.category == c]
    vc = d.label.value_counts()
    rows.append({"Category": c, "Comments": len(d), **{k: int(vc.get(k, 0)) for k in CLASSES},
                 **{f"{k} %": round(100 * vc.get(k, 0) / len(d), 1) for k in CLASSES}})
save(pd.DataFrame(rows), "table03_dataset_composition.csv")

# Duplicate comments within a category (not removed in the paper's analyses).
dup = []
for c in CATEGORIES:
    d = df[df.category == c]
    dup.append({"Category": c, "duplicate_rows_beyond_first": int(d.duplicated("text").sum()),
                "rows_involved": int(d.duplicated("text", keep=False).sum())})
dup = pd.DataFrame(dup)
dup.loc[len(dup)] = ["Total", dup.iloc[:, 1].sum(), dup.iloc[:, 2].sum()]
save(dup, "note_duplicates_within_category.csv")
