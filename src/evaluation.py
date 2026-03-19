"""src/evaluation.py — metrics, cascade logic, pretty-printing."""
from __future__ import annotations
from typing import Dict, List, Optional
import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix

LABEL_HEALTHY, LABEL_FAULT, LABEL_IR, LABEL_OR = 0, 1, 0, 1


def evaluate_stage(y_true, y_pred, stage_name, class_names) -> Dict:
    if len(y_true) == 0:
        return dict(stage=stage_name, accuracy=float("nan"),
                    balanced_accuracy=float("nan"), confusion_matrix=None,
                    per_class_recall=[], class_names=class_names)
    acc  = accuracy_score(y_true, y_pred)
    bacc = balanced_accuracy_score(y_true, y_pred)
    cm   = confusion_matrix(y_true, y_pred)
    pcr  = cm.diagonal() / cm.sum(axis=1)
    return dict(stage=stage_name, accuracy=float(acc),
                balanced_accuracy=float(bacc), confusion_matrix=cm,
                per_class_recall=pcr.tolist(), class_names=class_names)


def cascaded_predict(s1, s2, X, y_s2_true):
    y_pred_s1 = s1.predict(X)
    y_pred_s2 = np.full(len(X), -1, dtype=np.int32)
    fault_idx = np.where(y_pred_s1 == LABEL_FAULT)[0]
    if len(fault_idx) > 0:
        y_pred_s2[fault_idx] = s2.predict(X[fault_idx])
    return y_pred_s1, y_pred_s2


def overall_cascaded_metrics(y_s1_true, y_s2_true, y_pred_s1, y_pred_s2) -> Dict:
    def to3(s1, s2):
        out = np.zeros(len(s1), dtype=np.int32)
        for i in range(len(s1)):
            if s1[i] == LABEL_HEALTHY: out[i] = 0
            elif s2[i] == LABEL_IR:    out[i] = 1
            else:                      out[i] = 2
        return out
    y3t = to3(y_s1_true, y_s2_true)
    y3p = to3(y_pred_s1, y_pred_s2)
    acc  = accuracy_score(y3t, y3p)
    bacc = balanced_accuracy_score(y3t, y3p)
    cm   = confusion_matrix(y3t, y3p, labels=[0, 1, 2])
    pcr  = cm.diagonal() / cm.sum(axis=1)
    return dict(accuracy=float(acc), balanced_accuracy=float(bacc),
                confusion_matrix=cm, per_class_recall=pcr.tolist(),
                class_names=["Healthy", "IR-Fault", "OR-Fault"])


def print_confusion_matrix(cm, class_names, title):
    if cm is None: return
    print(f"\n  {title}")
    cw = max(12, max(len(n) for n in class_names) + 2)
    print(" " * (cw + 4) + "  ".join(f"{n:>{cw}}" for n in class_names))
    for i, row in enumerate(cm):
        print(f"  {class_names[i]:>{cw}}" + "  ".join(f"{int(v):>{cw}}" for v in row))