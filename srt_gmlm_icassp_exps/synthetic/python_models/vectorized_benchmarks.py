"""Vectorized GLM baselines (Lasso, ElasticNet, Ridge) for v2 synthetic experiments.

Uses pure scikit-learn ``LogisticRegression`` on the exact same precomputed train/val/test
split, trial seed, selection metric, and unified evaluation module (``metrics.py``) as
SRT-GMLM and MATLAB TensorReg models.

For ``vectorized_elasticnet``, tunes ``(C, l1_ratio)`` jointly via Optuna TPE using
``sklearn.linear_model.LogisticRegression(solver="saga", l1_ratio=..., C=...)``.
"""

from __future__ import annotations

from pathlib import Path
from time import perf_counter
from typing import Any, Dict, Optional, Sequence
import warnings

import numpy as np
import optuna
import pandas as pd
from sklearn.linear_model import LogisticRegression

from metrics import (
    compute_classification_metrics,
    compute_recovery_metrics,
    is_better_metric,
    metric_direction,
)

optuna.logging.set_verbosity(optuna.logging.WARNING)

MODEL_DISPLAY_NAMES = {
    "vectorized_lasso": "Vectorized-Lasso",
    "lasso": "Vectorized-Lasso",
    "vectorized_elasticnet": "Vectorized-ElasticNet",
    "elasticnet": "Vectorized-ElasticNet",
    "vectorized_ridge": "Vectorized-Ridge",
    "ridge": "Vectorized-Ridge",
}


def run_vectorized_benchmark_v2(
    model_name: str,
    split_data: Dict[str, Any],
    control_vars: Dict[str, Any],
    benchmark_cfg: Optional[Dict[str, Any]] = None,
    selection_metric: str = "val_au_roc",
    support_threshold: float = 1e-3,
) -> pd.DataFrame:
    """Fit and evaluate a pure sklearn LogisticRegression baseline on a precomputed split."""
    cfg = benchmark_cfg or {}
    seed = int(control_vars.get("seed", 0))
    fit_intercept = bool(cfg.get("fit_intercept", False))
    max_iter = int(cfg.get("max_iter", 250))
    tol = float(cfg.get("tol", 1e-3))
    refit_max_iter = int(cfg.get("refit_max_iter", 500))
    refit_tol = float(cfg.get("refit_tol", 1e-4))
    n_jobs = int(cfg.get("n_jobs", 1))

    dims = tuple(split_data["dims"])
    N = len(dims)
    X_tr_flat = np.asarray(split_data["X_tr"], dtype=np.float64).reshape(len(split_data["y_tr"]), -1)
    y_tr = np.asarray(split_data["y_tr"], dtype=np.int64).ravel()
    X_val_flat = np.asarray(split_data["X_val"], dtype=np.float64).reshape(len(split_data["y_val"]), -1)
    y_val = np.asarray(split_data["y_val"], dtype=np.int64).ravel()
    X_test_flat = np.asarray(split_data["X_test"], dtype=np.float64).reshape(len(split_data["y_test"]), -1)
    y_test = np.asarray(split_data["y_test"], dtype=np.int64).ravel()
    B_gt = split_data.get("B_gt")

    t0 = perf_counter()

    if model_name in ("vectorized_elasticnet", "elasticnet"):
        display_name = "Vectorized-ElasticNet"
        n_trials = int(cfg.get("n_trials", 30))
        c_min = float(cfg.get("c_min", 1e-4))
        c_max = float(cfg.get("c_max", 1e2))
        l1_min = float(cfg.get("l1_min", 0.0))
        l1_max = float(cfg.get("l1_max", 1.0))
        studies_dir = cfg.get("studies_dir", None)
        overwrite_study = bool(cfg.get("overwrite_study", False))

        direction = "minimize" if metric_direction(selection_metric) == "min" else "maximize"
        sampler = optuna.samplers.TPESampler(
            seed=3000 + 31 * seed + int(control_vars.get("n_train", 0)) + 7 * int(control_vars.get("cardinality", 0)),
            n_startup_trials=8,
        )

        study_name = (
            f"Vectorized-ElasticNet_c{control_vars.get('cardinality', 0)}"
            f"_s{seed}_n{control_vars.get('n_train', 0)}"
        )

        # Use thread-safe in-memory storage for multi-threaded Optuna trials (avoids SQLite locks on NFS)
        study = optuna.create_study(
            study_name=study_name,
            storage=None,
            direction=direction,
            sampler=sampler,
        )

        study.enqueue_trial({"C": 0.05, "l1_ratio": 1.0})
        study.enqueue_trial({"C": 0.05, "l1_ratio": 0.5})
        study.enqueue_trial({"C": 0.01, "l1_ratio": 0.0})

        fallback_val = float("inf") if direction == "minimize" else 0.0

        def objective(trial: optuna.Trial) -> float:
            C_val = float(trial.suggest_float("C", c_min, c_max, log=True))
            l1r_val = float(trial.suggest_float("l1_ratio", l1_min, l1_max))
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore")
                try:
                    clf = LogisticRegression(
                        C=C_val,
                        l1_ratio=l1r_val,
                        solver="saga",
                        fit_intercept=fit_intercept,
                        max_iter=max_iter,
                        tol=tol,
                        random_state=seed,
                    )
                    clf.fit(X_tr_flat, y_tr)
                    prob_v = clf.predict_proba(X_val_flat)[:, 1]
                    val_m = compute_classification_metrics(y_val, prob_v, prefix="val_")
                    score = float(val_m.get(selection_metric, float("nan")))
                    return score if np.isfinite(score) else fallback_val
                except Exception as exc:
                    trial.set_user_attr("error", str(exc))
                    return fallback_val

        study.optimize(objective, n_trials=n_trials, n_jobs=max(1, n_jobs), catch=(Exception,))

        if studies_dir is not None:
            sdir = Path(studies_dir)
            sdir.mkdir(parents=True, exist_ok=True)
            study.trials_dataframe().to_csv(sdir / f"{study_name}_trials.csv", index=False)

        best_C = float(study.best_trial.params["C"])
        best_l1_ratio = float(study.best_trial.params["l1_ratio"])

        # Final fit of best pure-sklearn LogisticRegression(solver="saga")
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore")
            best_clf = LogisticRegression(
                C=best_C,
                l1_ratio=best_l1_ratio,
                solver="saga",
                fit_intercept=fit_intercept,
                max_iter=refit_max_iter,
                tol=refit_tol,
                random_state=seed,
            ).fit(X_tr_flat, y_tr)

    elif model_name in ("vectorized_lasso", "lasso", "vectorized_ridge", "ridge"):
        is_lasso = model_name in ("vectorized_lasso", "lasso")
        display_name = "Vectorized-Lasso" if is_lasso else "Vectorized-Ridge"
        solver = "liblinear" if is_lasso else "lbfgs"
        best_l1_ratio = 1.0 if is_lasso else 0.0
        C_range = [
            float(c)
            for c in cfg.get(
                "C_range", (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)
            )
        ]

        best_val = float("nan")
        best_clf = None
        best_C = C_range[0]
        for C in C_range:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore")
                try:
                    clf = LogisticRegression(
                        C=C,
                        l1_ratio=best_l1_ratio,
                        solver=solver,
                        fit_intercept=fit_intercept,
                        max_iter=max_iter,
                        tol=tol,
                        random_state=seed,
                    ).fit(X_tr_flat, y_tr)
                    prob_v = clf.predict_proba(X_val_flat)[:, 1]
                    val_m = compute_classification_metrics(y_val, prob_v, prefix="val_")
                    cand_val = val_m.get(selection_metric, float("nan"))
                    if is_better_metric(cand_val, best_val, selection_metric):
                        best_val = cand_val
                        best_clf = clf
                        best_C = C
                except Exception:
                    continue

        if best_clf is None:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore")
                best_clf = LogisticRegression(
                    C=1.0,
                    l1_ratio=0.0,
                    solver="lbfgs",
                    fit_intercept=fit_intercept,
                    max_iter=refit_max_iter,
                    random_state=seed,
                ).fit(X_tr_flat, y_tr)
            best_C = 1.0
    else:
        raise ValueError(f"Unknown vectorized benchmark model: {model_name}")

    elapsed = perf_counter() - t0

    prob_tr = best_clf.predict_proba(X_tr_flat)[:, 1]
    prob_val = best_clf.predict_proba(X_val_flat)[:, 1]
    prob_test = best_clf.predict_proba(X_test_flat)[:, 1]

    tr_m = compute_classification_metrics(y_tr, prob_tr, prefix="train_")
    val_m = compute_classification_metrics(y_val, prob_val, prefix="val_")
    te_m = compute_classification_metrics(y_test, prob_test, prefix="test_")

    B_hat = best_clf.coef_.ravel().reshape(dims).astype(np.float64)
    rec_m = compute_recovery_metrics(
        B_hat=B_hat,
        B_gt=B_gt,
        Us_hat=None,
        Us_gt=None,
        support_threshold=support_threshold,
    )

    row: Dict[str, Any] = {
        **control_vars,
        "Model": display_name,
        "selection_metric": selection_metric,
        "support_threshold": float(support_threshold),
        **{f"rank_{i+1}": np.nan for i in range(N)},
        "cp_rank": np.nan,
        "tau": 0.0,
        **{f"lda_{i+1}": np.nan for i in range(N)},
        "best_C": float(best_C),
        "best_l1_ratio": float(best_l1_ratio),
        "time": float(elapsed),
        **tr_m,
        **val_m,
        **te_m,
        **rec_m,
    }
    return pd.DataFrame([row])
