"""Nested 5x3 subject-grouped CV runner for EEG-ADHD Tucker-GMLM models (non-staged joint HP search).

Supports:
  - Tucker-GMLM          (exact sweep r in [1..6], tau=0, ldas=(0,0))
  - RT-GMLM              (joint Optuna TPE: r in [1..6], tau in [1e-5, 1.0])
  - SRT-GMLM             (joint Optuna TPE: r, tau, lda1, lda2; D1=I, D2=I)
  - SRT-GMLM-Fused       (joint Optuna TPE: r, tau, lda1, lda2; D1=I, D2=D_diff)
  - SRT-GMLM-SparseFused (joint Optuna TPE: r, tau, lda1, lda2, alpha; D1=I, D2=[alpha*I; (1-alpha)*D_diff])

Hyperparameters are selected strictly by mean inner 3-fold epoch-level val_au_roc (zero test leakage),
then refit on the full outer train+val split (re-standardized on outer train+val) at full precision
(max_it=30, rmax=60) and evaluated on outer_test at both epoch and subject levels.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
from time import perf_counter
from typing import Any, Dict, List, Optional, Tuple
import warnings

import numpy as np
import optuna
import pandas as pd
import torch

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore", category=UserWarning)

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
from t_regs.manifolds.steifel import Steifel  # noqa: E402
from t_regs.models.glm.tucker_gmlm.tucker_gmlm import TuckerRegressor  # noqa: E402
from t_regs.models.regression.tucker_nn_bcd import TuckerRegressorBCD  # noqa: E402
from t_regs.solvers.manifold.factory import SolverFactory  # noqa: E402
from t_regs.solvers.manifold.rada import RADA_RGD  # noqa: E402


MODEL_CHOICES = (
    "Tucker-GMLM",
    "RT-GMLM",
    "SRT-GMLM",
    "SRT-GMLM-Fused",
    "SRT-GMLM-SparseFused",
)


def make_diff_matrix(n: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    D = torch.zeros((n - 1, n), device=device, dtype=dtype)
    idx = torch.arange(n - 1, device=device)
    D[idx, idx] = -1.0
    D[idx, idx + 1] = 1.0
    return D


def make_mode2_operator(
    p2: int,
    model_name: str,
    alpha: float,
    device: torch.device,
    dtype: torch.dtype,
    eye_cache: torch.Tensor,
    diff_cache: torch.Tensor,
) -> torch.Tensor:
    if model_name == "SRT-GMLM-Fused":
        return diff_cache
    if model_name == "SRT-GMLM-SparseFused":
        return torch.cat([float(alpha) * eye_cache, (1.0 - float(alpha)) * diff_cache], dim=0)
    return eye_cache


def fit_and_predict_tucker(
    X_tr_t: torch.Tensor,
    y_tr_t: torch.Tensor,
    X_ev_t: torch.Tensor,
    D1: torch.Tensor,
    D2: torch.Tensor,
    rank: int,
    tau: float,
    lda1: float,
    lda2: float,
    outer_max_it: int,
    rada_max_it: int,
    device: torch.device,
    dtype: torch.dtype,
    seed: int = 42,
    X_val_t: Optional[torch.Tensor] = None,
    y_val_t: Optional[torch.Tensor] = None,
    return_factors: bool = False,
) -> Tuple[np.ndarray, Optional[Dict[str, np.ndarray]]]:
    p1, p2 = X_tr_t.shape[1:]
    manifolds = [
        Steifel(n=d, p=rank, retraction="qr", device=device, dtype=dtype)
        for d in (p1, p2)
    ]
    tregs = TuckerRegressor(
        regression_type="logistic",
        feature_dims=(p1, p2),
        feature_ranks=(rank, rank),
        task_dims=(1,),
        task_ranks=(1,),
        feature_manifolds=manifolds,
        seed=seed,
    ).to(device=device, dtype=dtype)

    rada_base = dict(
        c1=0.1,
        max_it=rada_max_it,
        Tk=10,
        max_line_search=20,
        rho=1.5,
        tau_1=0.999,
        tau_2=0.9,
        zeta=1.0,
        zeta_BB_min=1e-12,
        zeta_BB_max=1e12,
        eps=1e-4,
        eps_floor=1e-5,
        eps_anneal_factor=0.1,
        max_it_ceil=rada_max_it,
        max_it_growth=1,
        max_time=90,
        max_function_evals=20000,
        verbosity=0,
    )

    sub_solvers: Dict[str, Any] = {}
    for m_idx, (fd, Dm, lval) in enumerate([(p1, D1, lda1), (p2, D2, lda2)], start=1):
        if lval > 0.0:
            rc = dict(rada_base)
            rc["R"] = float(lval * (Dm.shape[0] * rank) ** 0.5)
            rc["beta1"] = float(0.1 * fd * (rank ** 0.5))
            sub_solvers[f"U_{m_idx}"] = RADA_RGD(**rc)
        else:
            sub_solvers[f"U_{m_idx}"] = SolverFactory.create(
                "rgd_bb", {"min_gradient_norm": 1e-4, "max_it": 200, "verbosity": 0}
            )

    model = TuckerRegressorBCD(
        tregs,
        tau=float(tau),
        ldas=(float(lda1), float(lda2)),
        thetas=(0.0, 0.0),
        Ds=[D1, D2],
        Ls=[None, None],
        min_gradient_norm=1e-3,
        max_it=outer_max_it,
        subproblem_solvers=sub_solvers,
        lbfgs_config={
            "max_iter": 300,
            "tolerance_grad": 1e-8,
            "tolerance_change": 1e-9,
            "line_search_fn": "strong_wolfe",
        },
        init_with_hosvd_of_grad=False,
        init_with_lbfgs_full_glm=True,
        fit_intercept=True,
        verbosity=0,
        log_verbosity=0,
        device=device,
        dtype=dtype,
    )

    model.fit(X_tr_t, y_tr_t, X_val=X_val_t, y_val=y_val_t)

    with torch.no_grad():
        prob_ev = model.predict(X_ev_t).detach().cpu().numpy().ravel()
        if return_factors:
            prob_tr = model.predict(X_tr_t).detach().cpu().numpy().ravel()
            U1 = model.tucker_regressor.U_1.detach().cpu().numpy()
            U2 = model.tucker_regressor.U_2.detach().cpu().numpy()
            core = model.tucker_regressor.core.detach().cpu().numpy()
            B_hat = U1 @ core.reshape(U1.shape[1], U2.shape[1]) @ U2.T
            b0 = (
                float(model.tucker_regressor.intercept.detach().cpu().numpy().ravel()[0])
                if hasattr(model.tucker_regressor, "intercept")
                and model.tucker_regressor.intercept is not None
                else 0.0
            )
            extras = {
                "prob_tr": prob_tr,
                "U_1": U1,
                "U_2": U2,
                "core": core,
                "B_hat": B_hat,
                "b0": np.array([b0], dtype=np.float64),
            }
            return prob_ev, extras
    return prob_ev, None


def main() -> None:
    parser = argparse.ArgumentParser(description="EEG-ADHD nested 5x3 CV runner for Tucker-GMLM models.")
    parser.add_argument("--model", type=str, required=True, choices=MODEL_CHOICES)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--outer-k", type=int, default=5)
    parser.add_argument("--n-trials", type=int, default=None)
    parser.add_argument("--max-rank", type=int, default=10)
    parser.add_argument("--search-outer-it", type=int, default=20)
    parser.add_argument("--search-rada-it", type=int, default=30)
    parser.add_argument("--refit-outer-it", type=int, default=30)
    parser.add_argument("--refit-rada-it", type=int, default=60)
    parser.add_argument("--device", type=str, default="cuda:0")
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
    rows_dir = results_dir / "tucker_rows"
    studies_dir = results_dir / "optuna_studies"
    factors_dir = results_dir / "factors"
    for d in (rows_dir, studies_dir, factors_dir):
        d.mkdir(parents=True, exist_ok=True)

    out_csv = rows_dir / f"{args.model}_cv{args.outer_k}_f{args.fold}.csv"
    if out_csv.is_file() and not args.overwrite:
        print(f"[Skip] {out_csv.name} already exists.", flush=True)
        return

    default_trials = {
        "Tucker-GMLM": args.max_rank,
        "RT-GMLM": 70,
        "SRT-GMLM": 75,
        "SRT-GMLM-Fused": 75,
        "SRT-GMLM-SparseFused": 80,
    }
    n_trials = args.n_trials if args.n_trials is not None else default_trials[args.model]

    device = torch.device(args.device)
    dtype = torch.float64
    nested = load_eeg_nested_fold(args.data_npz, outer_k=args.outer_k, fold=args.fold, inner_k=3)
    p1, p2 = nested["dims"]

    # Pre-upload inner folds and operator caches to GPU once
    inner_gpu = []
    for inf in nested["inner_folds"]:
        inner_gpu.append(
            {
                "X_tr": torch.from_numpy(inf["X_tr"]).to(device=device, dtype=dtype),
                "y_tr": torch.from_numpy(inf["y_tr"].reshape(-1, 1)).to(device=device, dtype=dtype),
                "X_val": torch.from_numpy(inf["X_val"]).to(device=device, dtype=dtype),
                "y_val_t": torch.from_numpy(inf["y_val"].reshape(-1, 1)).to(device=device, dtype=dtype),
                "y_val_np": inf["y_val"],
                "subj_val": inf["subj_val"],
            }
        )

    D1 = torch.eye(p1, device=device, dtype=dtype)
    eye2 = torch.eye(p2, device=device, dtype=dtype)
    diff2 = make_diff_matrix(p2, device=device, dtype=dtype)

    t0_all = perf_counter()

    def eval_inner_cv(rank: int, tau: float, lda1: float, lda2: float, alpha: float) -> Tuple[float, float]:
        D2 = make_mode2_operator(p2, args.model, alpha, device, dtype, eye2, diff2)
        ep_aucs: List[float] = []
        ep_accs: List[float] = []
        for idx_in, fold_g in enumerate(inner_gpu):
            prob_v, _ = fit_and_predict_tucker(
                X_tr_t=fold_g["X_tr"],
                y_tr_t=fold_g["y_tr"],
                X_ev_t=fold_g["X_val"],
                D1=D1,
                D2=D2,
                rank=rank,
                tau=tau,
                lda1=lda1,
                lda2=lda2,
                outer_max_it=args.search_outer_it,
                rada_max_it=args.search_rada_it,
                device=device,
                dtype=dtype,
                seed=42 + 10 * args.fold + idx_in,
            )
            if not np.all(np.isfinite(prob_v)):
                return float("nan"), float("nan")
            m = compute_binary_metrics(fold_g["y_val_np"], prob_v, prefix="")
            ep_aucs.append(m["au_roc"])
            ep_accs.append(m["accuracy"])
        return float(np.mean(ep_aucs)), float(np.mean(ep_accs))

    best_params: Dict[str, Any] = {}
    best_inner_auc = float("-inf")
    best_inner_acc = float("nan")
    n_completed_trials = 0

    if args.model == "Tucker-GMLM":
        for r in range(1, args.max_rank + 1):
            mean_auc, mean_acc = eval_inner_cv(r, 0.0, 0.0, 0.0, 0.5)
            n_completed_trials += 1
            if np.isfinite(mean_auc) and mean_auc > best_inner_auc:
                best_inner_auc = mean_auc
                best_inner_acc = mean_acc
                best_params = {"rank": r, "tau": 0.0, "lda1": 0.0, "lda2": 0.0, "alpha": np.nan}
    else:
        db_path = studies_dir / f"{args.model}_cv{args.outer_k}_f{args.fold}.db"
        if args.overwrite and db_path.is_file():
            db_path.unlink()
        storage_url = f"sqlite:///{db_path}"
        study_name = f"{args.model}_cv{args.outer_k}_f{args.fold}"
        sampler = optuna.samplers.TPESampler(seed=2000 + 17 * args.fold, n_startup_trials=8)
        study = optuna.create_study(
            study_name=study_name,
            storage=storage_url,
            direction="maximize",
            sampler=sampler,
            load_if_exists=True,
        )

        # Enqueue warm anchors (fresh start) or broadened-region boundary probes (top-up)
        existing = len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE])
        if existing == 0:
            if args.model == "RT-GMLM":
                study.enqueue_trial({"rank": 2, "tau": 1e-2})
                study.enqueue_trial({"rank": 8, "tau": 2.0})
            elif args.model == "SRT-GMLM":
                study.enqueue_trial({"rank": 2, "tau": 1e-2, "lda1": 5e-3, "lda2": 2e-3})
                study.enqueue_trial({"rank": 8, "tau": 5.0, "lda1": 0.2, "lda2": 1e-2})
            elif args.model == "SRT-GMLM-Fused":
                study.enqueue_trial({"rank": 2, "tau": 1e-2, "lda1": 5e-3, "lda2": 1e-2})
                study.enqueue_trial({"rank": 8, "tau": 5.0, "lda1": 0.1, "lda2": 5e-2})
            elif args.model == "SRT-GMLM-SparseFused":
                study.enqueue_trial({"rank": 2, "tau": 1e-2, "lda1": 5e-3, "lda2": 2e-2, "alpha": 0.25})
                study.enqueue_trial({"rank": 8, "tau": 5.0, "lda1": 0.1, "lda2": 0.15, "alpha": 0.65})
        elif existing < n_trials:
            # Probe the newly broadened upper/lower regions right away during top-up
            if args.model == "RT-GMLM":
                study.enqueue_trial({"rank": 8, "tau": 5.0})
                study.enqueue_trial({"rank": 10, "tau": 20.0})
            elif args.model == "SRT-GMLM":
                study.enqueue_trial({"rank": 8, "tau": 5.0, "lda1": 0.25, "lda2": 0.01})
                study.enqueue_trial({"rank": 10, "tau": 20.0, "lda1": 0.15, "lda2": 0.0002})
            elif args.model == "SRT-GMLM-Fused":
                study.enqueue_trial({"rank": 8, "tau": 5.0, "lda1": 0.2, "lda2": 0.05})
                study.enqueue_trial({"rank": 10, "tau": 20.0, "lda1": 0.0002, "lda2": 0.2})
            elif args.model == "SRT-GMLM-SparseFused":
                study.enqueue_trial({"rank": 8, "tau": 5.0, "lda1": 0.2, "lda2": 0.2, "alpha": 0.65})
                study.enqueue_trial({"rank": 10, "tau": 20.0, "lda1": 0.0002, "lda2": 0.05, "alpha": 0.80})

        def objective(trial: optuna.Trial) -> float:
            r = trial.suggest_int("rank", 1, args.max_rank)
            tau = trial.suggest_float("tau", 1e-5, 50.0, log=True)
            if args.model == "RT-GMLM":
                lda1, lda2, alpha = 0.0, 0.0, 0.5
            elif args.model == "SRT-GMLM":
                lda1 = trial.suggest_float("lda1", 1e-4, 0.5, log=True)
                lda2 = trial.suggest_float("lda2", 1e-4, 0.35, log=True)
                alpha = 1.0
            elif args.model == "SRT-GMLM-Fused":
                lda1 = trial.suggest_float("lda1", 1e-4, 0.5, log=True)
                lda2 = trial.suggest_float("lda2", 1e-4, 0.35, log=True)
                alpha = 0.0
            elif args.model == "SRT-GMLM-SparseFused":
                lda1 = trial.suggest_float("lda1", 1e-4, 0.5, log=True)
                lda2 = trial.suggest_float("lda2", 1e-4, 0.35, log=True)
                alpha = trial.suggest_float("alpha", 0.02, 0.98)
            else:
                raise ValueError(args.model)

            try:
                mean_auc, mean_acc = eval_inner_cv(r, tau, lda1, lda2, alpha)
            except Exception as exc:
                trial.set_user_attr("error", str(exc))
                return 0.0
            if not np.isfinite(mean_auc):
                return 0.0
            trial.set_user_attr("inner_val_acc", mean_acc)
            return float(mean_auc)

        rem = max(0, n_trials - existing)
        if rem > 0:
            study.optimize(objective, n_trials=rem, catch=(Exception,))

        best_t = study.best_trial
        n_completed_trials = len(
            [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
        )
        best_inner_auc = float(best_t.value)
        best_inner_acc = float(best_t.user_attrs.get("inner_val_acc", float("nan")))
        bp = best_t.params
        best_params = {
            "rank": int(bp["rank"]),
            "tau": float(bp["tau"]),
            "lda1": float(bp.get("lda1", 0.0)),
            "lda2": float(bp.get("lda2", 0.0)),
            "alpha": float(bp["alpha"]) if "alpha" in bp else np.nan,
        }

    # Final refit on full outer_trainval at full precision (refit_outer_it, refit_rada_it)
    X_tv_t = torch.from_numpy(nested["X_trainval"]).to(device=device, dtype=dtype)
    y_tv_t = torch.from_numpy(nested["y_trainval"].reshape(-1, 1)).to(device=device, dtype=dtype)
    X_te_t = torch.from_numpy(nested["X_test"]).to(device=device, dtype=dtype)

    alpha_eval = 0.5 if not np.isfinite(best_params["alpha"]) else float(best_params["alpha"])
    D2_best = make_mode2_operator(p2, args.model, alpha_eval, device, dtype, eye2, diff2)

    prob_test, extras = fit_and_predict_tucker(
        X_tr_t=X_tv_t,
        y_tr_t=y_tv_t,
        X_ev_t=X_te_t,
        D1=D1,
        D2=D2_best,
        rank=int(best_params["rank"]),
        tau=float(best_params["tau"]),
        lda1=float(best_params["lda1"]),
        lda2=float(best_params["lda2"]),
        outer_max_it=args.refit_outer_it,
        rada_max_it=args.refit_rada_it,
        device=device,
        dtype=dtype,
        seed=42 + 100 * args.fold,
        return_factors=True,
    )
    elapsed = perf_counter() - t0_all
    assert extras is not None

    tr_m = compute_epoch_and_subject_metrics(
        nested["y_trainval"], extras["prob_tr"], nested["subj_trainval"], prefix="train_"
    )
    te_m = compute_epoch_and_subject_metrics(
        nested["y_test"], prob_test, nested["subj_test"], prefix="test_"
    )
    fac_m = compute_factor_structure_metrics(
        U1=extras["U_1"], U2=extras["U_2"], B_hat=extras["B_hat"], threshold=1e-3
    )

    # Save learned factors & predictions for EEG frequency-band interpretability plots
    np.savez_compressed(
        factors_dir / f"{args.model}_cv{args.outer_k}_f{args.fold}.npz",
        U_1=extras["U_1"],
        U_2=extras["U_2"],
        core=extras["core"],
        B_hat=extras["B_hat"],
        b0=extras["b0"],
        test_prob=prob_test,
        y_test=nested["y_test"],
        subj_test=nested["subj_test"],
        freqs=nested["freqs"],
        ch_names=nested["ch_names"],
    )

    row: Dict[str, Any] = {
        "outer_k": int(args.outer_k),
        "fold": int(args.fold),
        "Model": args.model,
        "n_trials": int(n_completed_trials),
        "rank": int(best_params["rank"]),
        "tau": float(best_params["tau"]),
        "lda_1": float(best_params["lda1"]),
        "lda_2": float(best_params["lda2"]),
        "fused_alpha": float(best_params["alpha"]),
        "best_C": np.nan,
        "best_l1_ratio": np.nan,
        "inner_cv_val_ep_au_roc": float(best_inner_auc),
        "inner_cv_val_ep_accuracy": float(best_inner_acc),
        "time": float(elapsed),
        **tr_m,
        **te_m,
        **fac_m,
    }

    tmp_csv = out_csv.with_suffix(".csv.tmp")
    pd.DataFrame([row]).to_csv(tmp_csv, index=False)
    tmp_csv.replace(out_csv)

    print(
        f"[{args.model}] cv{args.outer_k}_f{args.fold} | r={row['rank']} tau={row['tau']:.2e} "
        f"l1={row['lda_1']:.2e} l2={row['lda_2']:.2e} a={row['fused_alpha']:.2f} | "
        f"in_val_auc={row['inner_cv_val_ep_au_roc']:.4f} | "
        f"te_ep={row['test_ep_accuracy']:.4f}/{row['test_ep_au_roc']:.4f} | "
        f"te_su={row['test_subj_accuracy']:.4f}/{row['test_subj_au_roc']:.4f} | "
        f"u2_nnz={row['U_2_nnz_ratio']:.3f} tv={row['U_2_tv_ratio']:.3f} | dt={elapsed:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
