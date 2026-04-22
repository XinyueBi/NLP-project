"""
metrics.py
==========
Evaluation metrics for Audio Deepfake Detection.
Includes EER (Equal Error Rate), which is the standard metric in ASVspoof.
"""

import numpy as np
from sklearn.metrics import roc_curve, roc_auc_score


def compute_eer(labels, scores):
    """Compute Equal Error Rate (EER).

    The EER is the point where the False Acceptance Rate (FAR) equals
    the False Rejection Rate (FRR).

    Args:
        labels: Ground truth labels (0=bonafide, 1=spoof)
        scores: Predicted scores/probabilities for spoof class

    Returns:
        eer: Equal Error Rate (float, between 0 and 1)
        threshold: The threshold at which EER occurs
    """
    labels = np.array(labels)
    scores = np.array(scores)

    # Guard: need both classes for meaningful EER
    if len(np.unique(labels)) < 2:
        return 1.0, 0.5

    # Get FPR and TPR from ROC curve
    fpr, tpr, thresholds = roc_curve(labels, scores, pos_label=1)

    # FRR = 1 - TPR (False Rejection Rate)
    fnr = 1.0 - tpr

    # Find the point where FPR == FNR (or closest to it)
    abs_diff = np.abs(fpr - fnr)
    min_idx = np.argmin(abs_diff)

    eer = (fpr[min_idx] + fnr[min_idx]) / 2.0
    threshold = thresholds[min_idx]

    return eer, threshold


def compute_metrics(labels, scores):
    """Compute a suite of evaluation metrics.

    All binary classification metrics (accuracy, precision, recall, F1) are
    computed at the EER threshold, ensuring consistency with the confusion
    matrix and per-attack analysis.

    Args:
        labels: Ground truth (0=bonafide, 1=spoof)
        scores: Predicted probabilities for spoof class

    Returns:
        dict with keys: eer, eer_threshold, auc, accuracy, precision, recall, f1
    """
    labels = np.array(labels)
    scores = np.array(scores)

    # EER
    eer, eer_threshold = compute_eer(labels, scores)

    # AUC (may fail if only one class present, e.g. in smoke test mode)
    try:
        auc = roc_auc_score(labels, scores)
    except ValueError:
        auc = 0.0

    # Binary predictions at the EER threshold (consistent operating point)
    preds = (scores >= eer_threshold).astype(int)

    # Accuracy
    accuracy = np.mean(preds == labels)

    # Precision, Recall, F1 for spoof class
    tp = np.sum((preds == 1) & (labels == 1))
    fp = np.sum((preds == 1) & (labels == 0))
    fn = np.sum((preds == 0) & (labels == 1))

    precision = tp / (tp + fp + 1e-10)
    recall = tp / (tp + fn + 1e-10)
    f1 = 2 * precision * recall / (precision + recall + 1e-10)

    return {
        "eer": eer,
        "eer_threshold": eer_threshold,
        "auc": auc,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


if __name__ == "__main__":
    # Quick test with synthetic data
    np.random.seed(42)
    labels = np.array([0]*50 + [1]*50)
    scores = np.concatenate([
        np.random.uniform(0.0, 0.6, 50),   # bonafide (mostly low scores)
        np.random.uniform(0.4, 1.0, 50),   # spoof (mostly high scores)
    ])

    metrics = compute_metrics(labels, scores)
    print("Test metrics:")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")
