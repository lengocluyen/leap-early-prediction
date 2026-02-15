import logging
import math
from typing import Dict

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, roc_auc_score


def _precision_recall_at_k(y_true: pd.Series, y_proba: pd.Series, k: float) -> Dict[str, float]:
    n = len(y_true)
    if n == 0:
        return {"precision": np.nan, "recall": np.nan}

    top_n = int(math.ceil(k * n))
    top_n = max(1, top_n)

    frame = pd.DataFrame({"y_true": y_true.values, "y_proba": y_proba.values}).sort_values("y_proba", ascending=False)
    topk = frame.head(top_n)

    precision = float(topk["y_true"].mean())
    positives = int(frame["y_true"].sum())
    if positives == 0:
        logging.warning("Recall@k undefined because there are no positive labels in y_true.")
        recall = np.nan
    else:
        recall = float(topk["y_true"].sum() / positives)
    return {"precision": precision, "recall": recall}


def compute_metrics(y_true: pd.Series, y_proba: pd.Series, threshold: float = 0.5) -> Dict[str, float]:
    y_pred = (y_proba >= threshold).astype(int)

    out = {
        "roc_auc": roc_auc_score(y_true, y_proba),
        "f1": f1_score(y_true, y_pred),
        "pr_auc": average_precision_score(y_true, y_proba),
        "brier": brier_score_loss(y_true, y_proba),
    }

    at10 = _precision_recall_at_k(y_true, y_proba, 0.10)
    at20 = _precision_recall_at_k(y_true, y_proba, 0.20)

    out["precision_at_10"] = at10["precision"]
    out["recall_at_10"] = at10["recall"]
    out["precision_at_20"] = at20["precision"]
    out["recall_at_20"] = at20["recall"]
    return out
