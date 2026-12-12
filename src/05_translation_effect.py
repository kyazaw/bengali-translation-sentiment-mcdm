"""Table 8: effect of manual vs automatic (Google Translate) translation on
VADER and TextBlob labels. Table 9: example comments.

Table 9 selection: comments of 15-70 characters for which VADER_Manual agrees
with the human label and VADER_Auto does not, split into four transition
groups; two per group were drawn at random (seed 42) and comments containing
profanity, insults or sexual references were excluded after MANUAL screening.
Because that screening step cannot be scripted, this script writes (i) the
full candidate pool of each group, (ii) the unscreened seed-42 draw, and
(iii) Table 9 from the published selection in data/inputs/table09_selected_rows.csv.
"""
import pandas as pd
from common import load, scopes, TABLES, ROOT, SEED, save

df = load(common_rows=True)
mc = pd.read_csv(TABLES / "table06_mcnemar.csv")
rows = []
for tool in ["VADER", "TextBlob"]:
    man, aut = f"{tool}_Manual|pred", f"{tool}_Auto|pred"
    for scope, s in scopes(df):
        flips = ((s[man] == "Positive") & (s[aut] == "Negative")) | ((s[man] == "Negative") & (s[aut] == "Positive"))
        p = mc[(mc.scope == scope) & (mc.model_1 == f"{tool}_Manual")].p_holm.item()
        rows.append({"tool": tool, "category": scope, "n": len(s),
                     "label_disagreement_pct": round(100 * (s[man] != s[aut]).mean(), 1),
                     "pos_neg_flips_pct": round(100 * flips.mean(), 1),
                     "accuracy_manual": round((s[man] == s.label).mean(), 3),
                     "accuracy_auto": round((s[aut] == s.label).mean(), 3),
                     "p_holm_mcnemar": p})
save(pd.DataFrame(rows), "table08_translation_effect.csv")

# ---- Table 9 ----
full = load()
eligible = full[(full["VADER_Manual|pred"] == full.label) & (full["VADER_Auto|pred"] != full.label)
                & full.text.astype(str).str.len().between(15, 70)]
groups = [("Positive", "Neutral"), ("Negative", "Neutral"), ("Positive", "Negative"), ("Negative", "Positive")]
cols = ["category", "text", "label", "VADER_Manual|pred", "VADER_Auto|pred",
        "TextBlob_Manual|pred", "TextBlob_Auto|pred"]
pools, draws = [], []
for a, b in groups:
    g = eligible[(eligible.label == a) & (eligible["VADER_Auto|pred"] == b)][cols].copy()
    g.insert(0, "group", f"{a} to {b}")
    pools.append(g)
    draws.append(g.sample(2, random_state=SEED))
save(pd.concat(pools).rename_axis("row_id").reset_index(), "table09_candidate_pools.csv")
save(pd.concat(draws).rename_axis("row_id").reset_index(), "table09_seed42_draw_unscreened.csv")
sel = pd.read_csv(ROOT / "data" / "inputs" / "table09_selected_rows.csv")
t9 = full.loc[sel.row_id, cols].copy()
t9.insert(0, "group", sel.group.values)
save(t9.rename_axis("row_id").reset_index(), "table09_examples.csv")
