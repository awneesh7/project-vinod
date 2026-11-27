"""Accuracy and drift metrics."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, precision_score, recall_score, f1_score


def precision_at_top_k(labels, scores, fraction=0.01):
    labels = np.asarray(labels).astype(int); scores = np.asarray(scores)
    k = max(1, int(np.ceil(len(scores) * fraction)))
    idx = np.argsort(scores)[-k:]
    return float(labels[idx].mean()), int(k)


def recall_at_top_k(labels, scores, fraction=0.01):
    labels = np.asarray(labels).astype(int); scores = np.asarray(scores)
    k = max(1, int(np.ceil(len(scores) * fraction)))
    idx = np.argsort(scores)[-k:]
    return float(labels[idx].sum() / max(labels.sum(), 1))


def safe_auc(y, s):
    y = np.asarray(y)
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float("nan")


def evaluate_labeled_cases(df, score_col="ensemble_score", seed=21):
    """300-case review sample: 150 from the top-5% review pool, 150 random. Tuning/estimation set."""
    if "label" not in df:
        return {}
    pool = df[df[score_col] >= df[score_col].quantile(.95)]
    s1 = pool.sample(n=min(150, len(pool)), random_state=seed)
    s2 = df.drop(s1.index).sample(n=min(150, len(df) - len(s1)), random_state=seed)
    sample = pd.concat([s1, s2])
    top = sample.sort_values(score_col, ascending=False).head(max(1, int(len(sample) * .1)))
    return {"labeled_cases": int(len(sample)), "positives_in_sample": int(sample["label"].sum()),
            "sample_precision_top_10pct": float(top["label"].mean())}


def model_table(df, y):
    rows = []
    cols = {c: c.replace("depth_", "") for c in df.columns if c.startswith("depth_")}
    from .models import NAME_OF
    for c, short in cols.items():
        p, k = precision_at_top_k(y, df[c].values, .01)
        rows.append({"model": NAME_OF.get(short, short), "precision_top1pct": p, "recall_top1pct": recall_at_top_k(y, df[c].values, .01),
                     "avg_precision": float(average_precision_score(y, df[c].values)), "auc": safe_auc(y, df[c].values)})
    p, k = precision_at_top_k(y, df["ensemble_score"].values, .01)
    rows.append({"model": "AI Ensemble", "precision_top1pct": p, "recall_top1pct": recall_at_top_k(y, df["ensemble_score"].values, .01),
                 "avg_precision": float(average_precision_score(y, df["ensemble_score"].values)), "auc": safe_auc(y, df["ensemble_score"].values)})
    return pd.DataFrame(rows)


def alert_metrics(y, flag):
    y = np.asarray(y).astype(int); flag = np.asarray(flag).astype(int)
    return {"precision": float(precision_score(y, flag, zero_division=0)), "recall": float(recall_score(y, flag, zero_division=0)),
            "f1": float(f1_score(y, flag, zero_division=0)), "accuracy": float((y == flag).mean()),
            "tp": int(((y == 1) & (flag == 1)).sum()), "fp": int(((y == 0) & (flag == 1)).sum()),
            "fn": int(((y == 1) & (flag == 0)).sum()), "tn": int(((y == 0) & (flag == 0)).sum())}


def psi(expected, actual, bins=10):
    """Population Stability Index: <0.1 stable, 0.1-0.25 moderate drift, >0.25 major drift."""
    e = np.asarray(expected, float); a = np.asarray(actual, float)
    edges = np.unique(np.quantile(e, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    pe = np.histogram(e, edges)[0] / max(len(e), 1) + 1e-6
    pa = np.histogram(a, edges)[0] / max(len(a), 1) + 1e-6
    return float(np.sum((pa - pe) * np.log(pa / pe)))


def drift_table(df, cols):
    df = df.sort_values("timestamp"); h = len(df) // 2
    old, new = df.iloc[:h], df.iloc[h:]
    return pd.DataFrame([{"feature": c, "psi": psi(old[c], new[c])} for c in cols]).sort_values("psi", ascending=False)


def daily_accuracy(df):
    """Per-day alert precision/recall (needs ground-truth label column)."""
    if "label" not in df:
        return pd.DataFrame()
    d = df.assign(day=df["timestamp"].dt.date)
    rows = []
    for day, g in d.groupby("day"):
        m = alert_metrics(g["label"], g["is_alert"]); m["day"] = day; m["alerts"] = int(g["is_alert"].sum()); rows.append(m)
    return pd.DataFrame(rows)
