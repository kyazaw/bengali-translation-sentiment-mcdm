"""Shared loading, naming and helper functions.

All scripts read the released file data/raw/combined_comments.csv and write
their outputs to results/tables (CSV) and results/figures (PDF/PNG).
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "raw" / "combined_comments.csv"
TIMES = ROOT / "data" / "inputs" / "execution_times.csv"
TABLES = ROOT / "results" / "tables"
FIGURES = ROOT / "results" / "figures"
TABLES.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

SEED = 42
N_BOOT = 1000
CLASSES = ["Positive", "Neutral", "Negative"]
CATEGORIES = ["Entertainment", "Politics", "Religion", "Science & Health", "Sports"]

# paper name -> column prefix in the data file
TRANSFORMERS = {
    "BanglaBERT_BUET_NLP": "BanglaBERT_BUET_CSE_NLP",
    "BanglaBERT_Sagor": "BanglaBERT_sagor",
    "BanglaBERT_Kowsher": "BanglaBERT_kowsher",
    "mBERT": "mBERT",
    "XLM-R": "XLM",
}
LEXICON = {
    "VADER_Auto": "Auto_VADAR",
    "VADER_Manual": "Man_VADAR",
    "TextBlob_Auto": "Auto_TextBlob",
    "TextBlob_Manual": "Man_TextBlob",
}
ALL_MODELS = {**TRANSFORMERS, **LEXICON}
FAMILIES = {"Transformer": list(TRANSFORMERS), "Lexicon": list(LEXICON)}


def load(common_rows: bool = False) -> pd.DataFrame:
    """Load the 15,019 comments with tidy names.

    Ground-truth labels are stripped of surrounding whitespace (some Politics
    labels carry a trailing space). One Politics comment has no output from the
    manual-translation lexicon pipelines; with ``common_rows=True`` it is
    dropped so that every model is scored on the same 15,018 comments.
    """
    df = pd.read_csv(DATA, encoding="utf-8-sig")
    df = df.rename(columns={"Preprocessed_Bangla_Comments": "text",
                            "Manual labelling_validation": "label",
                            "Genre": "category"})
    df["label"] = df["label"].astype(str).str.strip()
    df["category"] = df["category"].replace({"Science": "Science & Health"})
    for name, pre in ALL_MODELS.items():
        df[f"{name}|pred"] = df[f"{pre}_class"].astype("string").str.strip()
        df[f"{name}|Positive"] = df[f"{pre}_pos prob"]
        df[f"{name}|Negative"] = df[f"{pre}_neg prob"]
        df[f"{name}|Neutral"] = df[f"{pre}_neu prob"]
    if common_rows:
        df = df[df[[f"{m}|pred" for m in ALL_MODELS]].notna().all(axis=1)]
    return df.reset_index(drop=True)


def model_rows(df: pd.DataFrame, model: str) -> pd.DataFrame:
    """Rows on which a model has an output (all rows except, for the two
    manual-translation lexicon pipelines, the one missing comment)."""
    return df[df[f"{model}|pred"].notna()]


def scopes(df: pd.DataFrame):
    """Yield ('All', df) followed by each category."""
    yield "All", df
    for c in CATEGORIES:
        yield c, df[df["category"] == c]


def execution_times() -> pd.DataFrame:
    """Mean execution time per comment (s), by model and category."""
    return pd.read_csv(TIMES)


def holm(p):
    """Holm step-down adjustment."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def save(df: pd.DataFrame, name: str, **kw):
    path = TABLES / name
    df.to_csv(path, index=kw.pop("index", False), encoding="utf-8-sig", **kw)
    print(f"  wrote {path.relative_to(ROOT)}")
