"""Unified classification, estimation, and support-recovery metrics for Python & MATLAB models."""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)


def sigmoid(eta: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid."""
    eta = np.asarray(eta, dtype=np.float64)
    return np.where(eta >= 0, 1.0 / (1.0 + np.exp(-eta)), np.exp(eta) / (1.0 + np.exp(eta)))


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    prefix: str = "",
) -> Dict[str, float]:
    """Compute standardized binary classification metrics from ground-truth labels and probabilities.

    Returns keys (with optional prefix):
      - score (accuracy at 0.5 threshold)
      - loss (mean binary cross-entropy)
      - au_roc
      - au_prc
      - f1
      - balanced_accuracy
    """
    y_t = np.asarray(y_true, dtype=np.float64).ravel()
    p = np.asarray(y_prob, dtype=np.float64).ravel()
    p_clip = np.clip(p, 1e-12, 1.0 - 1e-12)
    y_hat = (p >= 0.5).astype(np.int64)
    y_int = (y_t >= 0.5).astype(np.int64)

    bce = float(-np.mean(y_t * np.log(p_clip) + (1.0 - y_t) * np.log(1.0 - p_clip)))
    acc = float(accuracy_score(y_int, y_hat))
    bal_acc = float(balanced_accuracy_score(y_int, y_hat))
    f1 = float(f1_score(y_int, y_hat, zero_division=0))

    if len(np.unique(y_int)) > 1 and np.all(np.isfinite(p)):
        au_roc = float(roc_auc_score(y_int, p))
        au_prc = float(average_precision_score(y_int, p))
    else:
        au_roc = float("nan")
        au_prc = float("nan")

    raw = {
        "score": acc,
        "loss": bce,
        "au_roc": au_roc,
        "au_prc": au_prc,
        "f1": f1,
        "balanced_accuracy": bal_acc,
    }
    return {f"{prefix}{k}": v for k, v in raw.items()}


def metric_direction(selection_metric: str) -> str:
    """Return 'min' for loss metrics and 'max' for score/AU-ROC/F1 metrics."""
    if selection_metric.endswith("loss"):
        return "min"
    return "max"


def is_better_metric(candidate: float, best: float, selection_metric: str) -> bool:
    """Compare candidate vs best metric respecting minimize/maximize direction."""
    if not np.isfinite(candidate):
        return False
    if not np.isfinite(best):
        return True
    if metric_direction(selection_metric) == "min":
        return candidate < best
    return candidate > best


def compute_subspace_distance(
    U_hat: np.ndarray,
    U_true: np.ndarray,
    sv_tol: float = 1e-12,
) -> float:
    """Rotation- and scale-invariant chordal subspace distance between col(U_hat) and col(U_true).

    Works for both orthonormal Stiefel factors (SRT-GMLM) and arbitrary non-orthonormal
    factors (CP-GLM, Sparse-CP-GLM, TuckerReg). Zeroed columns do not contribute spurious
    basis directions because basis extraction filters singular values > sv_tol.
    """
    Uh = np.asarray(U_hat, dtype=np.float64)
    Ut = np.asarray(U_true, dtype=np.float64)
    if Uh.ndim == 1:
        Uh = Uh[:, None]
    if Ut.ndim == 1:
        Ut = Ut[:, None]

    def _orth_projector(U: np.ndarray) -> tuple[np.ndarray, int]:
        if U.size == 0 or not np.all(np.isfinite(U)):
            return np.zeros((U.shape[0], U.shape[0]), dtype=np.float64), 0
        u_svd, s_svd, _ = np.linalg.svd(U, full_matrices=False)
        keep = s_svd > sv_tol
        Q = u_svd[:, keep]
        return Q @ Q.T, int(keep.sum())

    P_hat, r_hat = _orth_projector(Uh)
    P_true, r_true = _orth_projector(Ut)
    denom_r = max(r_hat, r_true, 1)
    return float(np.linalg.norm(P_hat - P_true, ord="fro") / np.sqrt(2.0 * denom_r))


def compute_factor_row_support_metrics(
    U_hat: np.ndarray,
    U_true: np.ndarray,
    threshold: float = 1e-3,
) -> Dict[str, float]:
    """Compute rotation-invariant mode-wise factor row support recovery metrics.

    Entries of U_hat with |U_hat[i, j]| < threshold are treated as zero; row i is predicted
    active iff at least one entry in row i has |U_hat[i, j]| >= threshold.
    Ground-truth row i is active iff max_j |U_true[i, j]| > 0.
    """
    Uh = np.asarray(U_hat, dtype=np.float64)
    Ut = np.asarray(U_true, dtype=np.float64)
    if Uh.ndim == 1:
        Uh = Uh[:, None]
    if Ut.ndim == 1:
        Ut = Ut[:, None]

    # Threshold entry magnitudes first, then check row activity
    Uh_thresh = np.where(np.abs(Uh) >= threshold, Uh, 0.0)
    pred_active = np.any(Uh_thresh != 0.0, axis=1)
    true_active = np.any(np.abs(Ut) > 0.0, axis=1)

    tp = int(np.sum(pred_active & true_active))
    fp = int(np.sum(pred_active & (~true_active)))
    fn = int(np.sum((~pred_active) & true_active))
    tn = int(np.sum((~pred_active) & (~true_active)))

    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = float(2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else float("nan")

    return {
        "supp_f1": f1,
        "supp_precision": precision,
        "supp_recall": recall,
        "supp_fpr": fpr,
        "supp_pred_card": float(np.sum(pred_active)),
        "supp_true_card": float(np.sum(true_active)),
    }


def compute_recovery_metrics(
    B_hat: np.ndarray,
    B_gt: Optional[np.ndarray] = None,
    Us_hat: Optional[Sequence[np.ndarray]] = None,
    Us_gt: Optional[Sequence[np.ndarray]] = None,
    nnz_tol: float = 1e-5,
    support_threshold: float = 1e-3,
) -> Dict[str, float]:
    """Compute tensor coefficient recovery, sparsity, subspace, and row-support recovery metrics."""
    Bh = np.asarray(B_hat, dtype=np.float64)
    metrics: Dict[str, float] = {
        "B_nnz_ratio": float(np.mean(np.abs(Bh) >= nnz_tol)),
    }

    if B_gt is not None:
        Bt = np.asarray(B_gt, dtype=np.float64)
        denom = float(np.linalg.norm(Bt))
        metrics["rel_coef_error"] = (
            float(np.linalg.norm(Bh - Bt) / denom) if denom > 0 else float("nan")
        )

    if Us_hat is not None:
        sparse_f1s = []
        sparse_precs = []
        sparse_recs = []
        sparse_fprs = []

        for m, U_h in enumerate(Us_hat, start=1):
            Uh = np.asarray(U_h, dtype=np.float64)
            metrics[f"U_{m}_nnz_ratio"] = float(np.mean(np.abs(Uh) >= nnz_tol))

            if Us_gt is not None and m - 1 < len(Us_gt):
                Ut = np.asarray(Us_gt[m - 1], dtype=np.float64)
                metrics[f"U_{m}_subspace_dist"] = compute_subspace_distance(Uh, Ut)
                supp = compute_factor_row_support_metrics(
                    Uh, Ut, threshold=support_threshold
                )
                for k, v in supp.items():
                    metrics[f"U_{m}_{k}"] = v
                # Aggregate over genuinely sparse modes (true cardinality < mode dimension)
                if supp["supp_true_card"] < Ut.shape[0]:
                    sparse_f1s.append(supp["supp_f1"])
                    sparse_precs.append(supp["supp_precision"])
                    sparse_recs.append(supp["supp_recall"])
                    if np.isfinite(supp["supp_fpr"]):
                        sparse_fprs.append(supp["supp_fpr"])

        if sparse_f1s:
            metrics["mean_sparse_supp_f1"] = float(np.mean(sparse_f1s))
            metrics["mean_sparse_supp_precision"] = float(np.mean(sparse_precs))
            metrics["mean_sparse_supp_recall"] = float(np.mean(sparse_recs))
            metrics["mean_sparse_supp_fpr"] = (
                float(np.mean(sparse_fprs)) if sparse_fprs else float("nan")
            )

    return metrics
