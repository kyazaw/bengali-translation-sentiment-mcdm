"""CRITIC weighting, TOPSIS and COPRAS.

Criteria order: Accuracy, Weighted F1, Time (cost), Consistency.
"""
import numpy as np
import pandas as pd

CRITERIA = ["Accuracy", "Weighted F1", "Time (s)", "Consistency"]
BENEFIT = np.array([True, True, False, True])


def critic(X: np.ndarray, benefit=BENEFIT) -> np.ndarray:
    """CRITIC weights. Min-max normalisation (cost criteria reversed),
    population standard deviation, Pearson correlation,
    C_j = sigma_j * sum_k (1 - r_jk), w_j = C_j / sum C."""
    X = np.asarray(X, float)
    mn, mx = X.min(0), X.max(0)
    rng = np.where(mx - mn == 0, 1, mx - mn)
    N = np.where(benefit, (X - mn) / rng, (mx - X) / rng)
    sigma = N.std(0, ddof=0)
    R = np.corrcoef(N, rowvar=False)
    C = sigma * (1 - R).sum(0)
    return C / C.sum()


def topsis(X: np.ndarray, w: np.ndarray, benefit=BENEFIT) -> pd.DataFrame:
    """TOPSIS with vector normalisation. Returns S+, S-, C."""
    X = np.asarray(X, float)
    V = X / np.sqrt((X ** 2).sum(0)) * w
    ideal = np.where(benefit, V.max(0), V.min(0))
    anti = np.where(benefit, V.min(0), V.max(0))
    s_pos = np.sqrt(((V - ideal) ** 2).sum(1))
    s_neg = np.sqrt(((V - anti) ** 2).sum(1))
    return pd.DataFrame({"S+": s_pos, "S-": s_neg, "C": s_neg / (s_pos + s_neg)})


def copras(X: np.ndarray, w: np.ndarray, benefit=BENEFIT) -> pd.DataFrame:
    """COPRAS with sum normalisation. Returns S+, S-, Q, U."""
    X = np.asarray(X, float)
    benefit = np.asarray(benefit, bool)
    D = X / X.sum(0) * w
    s_plus = D[:, benefit].sum(1)
    s_minus = D[:, ~benefit].sum(1)
    if (~benefit).any():
        q = s_plus + (s_minus.min() * s_minus.sum()) / (s_minus * (s_minus.min() / s_minus).sum())
    else:  # no cost criterion (e.g. the "no time" check): Q reduces to S+
        q = s_plus
    return pd.DataFrame({"S+": s_plus, "S-": s_minus, "Q": q, "U": q / q.max()})


def rank_desc(values) -> np.ndarray:
    """Rank 1 = largest value (ties share the lower rank)."""
    return pd.Series(values).rank(ascending=False, method="min").astype(int).values
