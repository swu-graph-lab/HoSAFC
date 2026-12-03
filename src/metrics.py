from __future__ import annotations

import numpy as np
from sklearn import metrics
from scipy.optimize import linear_sum_assignment


def clustering_scores(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    labels_true = np.unique(y_true)
    labels_pred = np.unique(y_pred)
    C = np.zeros((labels_true.size, labels_pred.size), dtype=np.int64)
    for i, a in enumerate(labels_true):
        for j, b in enumerate(labels_pred):
            C[i, j] = np.sum((y_true == a) & (y_pred == b))
    ri, ci = linear_sum_assignment(C.max() - C)
    acc = C[ri, ci].sum() / len(y_true)
    nmi = metrics.normalized_mutual_info_score(y_true, y_pred)
    ari = metrics.adjusted_rand_score(y_true, y_pred)
    f1 = metrics.f1_score(y_true, _remap_pred(y_true, y_pred), average='macro')
    return {'acc': float(acc), 'nmi': float(nmi), 'ari': float(ari), 'f1': float(f1)}


def _remap_pred(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    labels_true = np.unique(y_true)
    labels_pred = np.unique(y_pred)
    C = np.zeros((labels_true.size, labels_pred.size), dtype=np.int64)
    for i, a in enumerate(labels_true):
        for j, b in enumerate(labels_pred):
            C[i, j] = np.sum((y_true == a) & (y_pred == b))
    ri, ci = linear_sum_assignment(C.max() - C)
    mapping = {labels_pred[j]: labels_true[i] for i, j in zip(ri, ci)}
    return np.array([mapping.get(x, x) for x in y_pred])
