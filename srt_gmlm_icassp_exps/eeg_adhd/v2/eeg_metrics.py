"""Unified epoch-level, subject-level, and factor-structure metrics for EEG-ADHD v2."""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)


def sigmoid(eta: np.ndarray) -> np.ndarray:
    eta = np.asarray(eta, dtype=np.float64)
    return np.where(eta >= 0, 1.0 / (1.0 + np.exp(-eta)), np.exp(eta) / (1.0 + np.exp(eta)))


def compute_binary_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    prefix: str = "",
) -> Dict[str, float]:
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    p = np.asarray(y_prob, dtype=np.float64).ravel()
    p_clip = np.clip(p, 1e-12, 1.0 - 1e-12)
    y_hat = (p >= 0.5).astype(np.int64)
    y_int = (yt >= 0.5).astype(np.int64)

    bce = float(-np.mean(yt * np.log(p_clip) + (1.0 - yt) * np.log(1.0 - p_clip)))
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
        "accuracy": acc,
        "loss": bce,
        "au_roc": au_roc,
        "au_prc": au_prc,
        "f1": f1,
        "balanced_accuracy": bal_acc,
    }
    return {f"{prefix}{k}": v for k, v in raw.items()}


def compute_epoch_and_subject_metrics(
    y_epoch: np.ndarray,
    prob_epoch: np.ndarray,
    subj_ids: np.ndarray,
    prefix: str = "test_",
) -> Dict[str, float]:
    """Compute both epoch-level and subject-aggregated (mean probability) metrics."""
    ep_m = compute_binary_metrics(y_epoch, prob_epoch, prefix=f"{prefix}ep_")

    df_s = (
        pd.DataFrame(
            {
                "subj": np.asarray(subj_ids, dtype=str).ravel(),
                "y": np.asarray(y_epoch, dtype=np.float64).ravel(),
                "prob": np.asarray(prob_epoch, dtype=np.float64).ravel(),
            }
        )
        .groupby("subj", sort=False)
        .mean()
    )
    su_m = compute_binary_metrics(
        df_s["y"].to_numpy(), df_s["prob"].to_numpy(), prefix=f"{prefix}subj_"
    )
    return {**ep_m, **su_m}


def compute_factor_structure_metrics(
    U1: Optional[np.ndarray] = None,
    U2: Optional[np.ndarray] = None,
    B_hat: Optional[np.ndarray] = None,
    threshold: float = 1e-3,
) -> Dict[str, float]:
    """Compute channel/frequency sparsity, total variation, and fusion diagnostics."""
    out: Dict[str, float] = {
        "B_nnz_ratio": float(np.mean(np.abs(B_hat) >= 1e-5)) if B_hat is not None else float("nan"),
        "U_1_nnz_ratio": float("nan"),
        "U_1_active_rows": float("nan"),
        "U_2_nnz_ratio": float("nan"),
        "U_2_active_rows": float("nan"),
        "U_2_tv_ratio": float("nan"),
        "U_2_fused_frac": float("nan"),
    }
    if U1 is not None:
        A1 = np.asarray(U1, dtype=np.float64)
        if A1.ndim == 1:
            A1 = A1[:, None]
        out["U_1_nnz_ratio"] = float(np.mean(np.abs(A1) >= threshold))
        out["U_1_active_rows"] = float(np.sum(np.any(np.abs(A1) >= threshold, axis=1)))
    if U2 is not None:
        A2 = np.asarray(U2, dtype=np.float64)
        if A2.ndim == 1:
            A2 = A2[:, None]
        out["U_2_nnz_ratio"] = float(np.mean(np.abs(A2) >= threshold))
        out["U_2_active_rows"] = float(np.sum(np.any(np.abs(A2) >= threshold, axis=1)))
        diffs = np.abs(np.diff(A2, axis=0))
        denom = max(float(np.abs(A2).sum()), 1e-12)
        out["U_2_tv_ratio"] = float(diffs.sum() / denom)
        out["U_2_fused_frac"] = float(np.mean(diffs < threshold))
    return out
