"""Nested 5x3 subject-grouped CV runner for the EEG-ADHD flat baseline:
  - Vectorized-ElasticNet: pure sklearn.linear_model.LogisticRegression(solver="saga") + Optuna TPE

Hyperparameters are selected strictly by mean inner 3-fold epoch-level val_au_roc, then
refit on the full outer train+val split and evaluated on outer_test (epoch & subject levels).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
from time import perf_counter
from typing import Any, Dict, List, Tuple
import warnings

import numpy as np
import optuna
import pandas as pd
from sklearn.linear_model import LogisticRegression

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parents[3]
V2_DIR = Path(__file__).resolve().parent
for p in (str(REPO_ROOT), str(V2_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from srt_gmlm_icassp_exps.eeg_adhd.prepare_eeg_adhd_data import load_eeg_nested_fold  # noqa: E402
from eeg_metrics import (  # noqa: E402
    compute_binary_metrics,
    compute_epoch_and_subject_metrics,
    compute_factor_structure_metrics,
)


def run_elasticnet_fold(
    nested: Dict[str, Any],
    studies_dir: Path,
    n_trials: int = 40,
    max_iter: int = 1000,
    tol: float = 1e-4,
    n_jobs: int = 6,
    overwrite: bool = False,
) -> Dict[str, Any]:
    """Tune pure sklearn LogisticRegression(solver='saga', l1_ratio, C) with Optuna over 3 inner folds."""
    t0 = perf_counter()
    dims = nested["dims"]
    outer_k = int(nested["outer_k"])
    fold = int(nested["fold"])

    inner_flat = [
        (
            inf["X_tr"].reshape(len(inf["y_tr"]), -1),
            inf["y_tr"].ravel().astype(int),
            inf["X_val"].reshape(len(inf["y_val"]), -1),
            inf["y_val"].ravel().astype(int),
        )
        for inf in nested["inner_folds"]
    ]

    studies_dir.mkdir(parents=True, exist_ok=True)
    study_name = f"Vectorized-ElasticNet_cv{outer_k}_f{fold}"

    # Use thread-safe in-memory storage when running multi-threaded Optuna trials (avoids SQLite locks on NFS)
    study = optuna.create_study(
        study_name=study_name,
        storage=None,
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=2000 + 17 * fold, n_startup_trials=8),
    )

    study.enqueue_trial({"C": 0.05, "l1_ratio": 0.5})
    study.enqueue_trial({"C": 0.10, "l1_ratio": 1.0})
    study.enqueue_trial({"C": 0.01, "l1_ratio": 0.0})

    def _fit_one_inner(args_tuple: Tuple[int, float, float]) -> Tuple[float, float]:
        idx, C_val, l1r_val = args_tuple
        Xtr, ytr, Xva, yva = inner_flat[idx]
        clf = LogisticRegression(
            C=float(C_val),
            l1_ratio=float(l1r_val),
            solver="saga",
            fit_intercept=True,
            max_iter=max_iter,
            tol=tol,
            random_state=42 + 10 * fold + idx,
        )
        clf.fit(Xtr, ytr)
        pv = clf.predict_proba(Xva)[:, 1]
        m = compute_binary_metrics(yva, pv, prefix="")
        return float(m["au_roc"]), float(m["accuracy"])

    def objective(trial: optuna.Trial) -> float:
        C_val = float(trial.suggest_float("C", 1e-4, 1e2, log=True))
        l1r_val = float(trial.suggest_float("l1_ratio", 0.0, 1.0))
        try:
            with ThreadPoolExecutor(max_workers=min(3, max(1, n_jobs))) as pool:
                res = list(pool.map(_fit_one_inner, [(i, C_val, l1r_val) for i in range(len(inner_flat))]))
            aucs = [r[0] for r in res]
            accs = [r[1] for r in res]
            m_auc = float(np.mean(aucs))
            m_acc = float(np.mean(accs))
        except Exception as exc:
            trial.set_user_attr("error", str(exc))
            return 0.0
        if not np.isfinite(m_auc):
            return 0.0
        trial.set_user_attr("inner_val_acc", m_acc)
        return m_auc

    # Each trial evaluates 3 inner folds in parallel; scale Optuna workers to n_jobs // 3
    optuna_jobs = max(1, n_jobs // 3)
    study.optimize(objective, n_trials=n_trials, n_jobs=optuna_jobs, catch=(Exception,))

    # Persist trial history CSV cleanly
    study.trials_dataframe().to_csv(studies_dir / f"{study_name}_trials.csv", index=False)

    best_t = study.best_trial
    best_C = float(best_t.params["C"])
    best_l1r = float(best_t.params["l1_ratio"])
    best_auc = float(best_t.value)
    best_acc = float(best_t.user_attrs.get("inner_val_acc", float("nan")))
    n_completed = len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE])

    # Refit winning sklearn LogisticRegression(solver="saga") on full outer train+val
    X_tv = nested["X_trainval"].reshape(len(nested["y_trainval"]), -1)
    y_tv = nested["y_trainval"].ravel().astype(int)
    X_te = nested["X_test"].reshape(len(nested["y_test"]), -1)

    clf_fin = LogisticRegression(
        C=best_C,
        l1_ratio=best_l1r,
        solver="saga",
        fit_intercept=True,
        max_iter=max(max_iter, 2000),
        tol=tol,
        random_state=42 + 100 * fold,
    )
    clf_fin.fit(X_tv, y_tv)
    elapsed = perf_counter() - t0

    prob_tv = clf_fin.predict_proba(X_tv)[:, 1]
    prob_te = clf_fin.predict_proba(X_te)[:, 1]
    tr_m = compute_epoch_and_subject_metrics(y_tv, prob_tv, nested["subj_trainval"], prefix="train_")
    te_m = compute_epoch_and_subject_metrics(nested["y_test"], prob_te, nested["subj_test"], prefix="test_")
    fac_m = compute_factor_structure_metrics(B_hat=clf_fin.coef_.ravel().reshape(dims))

    return {
        "outer_k": outer_k,
        "fold": fold,
        "Model": "Vectorized-ElasticNet",
        "n_trials": int(n_completed),
        "rank": np.nan,
        "tau": 0.0,
        "lda_1": np.nan,
        "lda_2": np.nan,
        "fused_alpha": np.nan,
        "best_C": best_C,
        "best_l1_ratio": best_l1r,
        "inner_cv_val_ep_au_roc": best_auc,
        "inner_cv_val_ep_accuracy": best_acc,
        "time": float(elapsed),
        **tr_m,
        **te_m,
        **fac_m,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="EEG-ADHD nested 5x3 CV flat baseline runner.")
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--outer-k", type=int, default=5)
    parser.add_argument("--models", type=str, default="Vectorized-ElasticNet")
    parser.add_argument("--enet-trials", type=int, default=40)
    parser.add_argument("--enet-max-iter", type=int, default=1000)
    parser.add_argument("--n-jobs", type=int, default=6)
    parser.add_argument(
        "--data-npz",
        type=str,
        default=str(REPO_ROOT / "data/eeg_adhd/v2/eeg_adhd_logpsd_15s_n4.npz"),
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default=str(REPO_ROOT / "srt_gmlm_icassp_exps/eeg_adhd/results/v2"),
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    rows_dir = results_dir / "flat_rows"
    studies_dir = results_dir / "optuna_studies"
    rows_dir.mkdir(parents=True, exist_ok=True)
    nested = load_eeg_nested_fold(args.data_npz, outer_k=args.outer_k, fold=args.fold, inner_k=3)

    requested = [m.strip() for m in args.models.split(",") if m.strip()]
    runners = {
        "Vectorized-ElasticNet": lambda: run_elasticnet_fold(
            nested,
            studies_dir=studies_dir,
            n_trials=args.enet_trials,
            max_iter=args.enet_max_iter,
            n_jobs=args.n_jobs,
            overwrite=args.overwrite,
        ),
    }

    for model_name in requested:
        if model_name not in runners:
            raise ValueError(f"Unknown model: {model_name}")
        out_csv = rows_dir / f"{model_name}_cv{args.outer_k}_f{args.fold}.csv"
        if out_csv.is_file() and not args.overwrite:
            print(f"[Skip] {out_csv.name} already exists.", flush=True)
            continue
        row = runners[model_name]()
        tmp_csv = out_csv.with_suffix(".csv.tmp")
        pd.DataFrame([row]).to_csv(tmp_csv, index=False)
        tmp_csv.replace(out_csv)
        print(
            f"[{model_name}] cv{args.outer_k}_f{args.fold} | C={row['best_C']:.4g} l1r={row['best_l1_ratio']:.2f} | "
            f"in_val_auc={row['inner_cv_val_ep_au_roc']:.4f} | "
            f"te_ep={row['test_ep_accuracy']:.4f}/{row['test_ep_au_roc']:.4f} | "
            f"te_su={row['test_subj_accuracy']:.4f}/{row['test_subj_au_roc']:.4f} | dt={row['time']:.1f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
