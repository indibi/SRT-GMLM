"""Shared builder, evaluation, Optuna storage, and WandB helpers for v2 Tucker-GMLM tuning.

All three models (Tucker-GMLM, RT-GMLM, SRT-GMLM) share the improved ``TuckerRegressorBCD``
solver (fixed RADA-RGD, zero-CUDA-sync inner loops, sign-normalized QR Stiefel retraction,
and Iteration-0 core refinement) so solver differences do not confound the ablation.
"""

from __future__ import annotations

from copy import deepcopy
import os
from pathlib import Path
import sys
from time import perf_counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import optuna
import pandas as pd
import torch
import wandb

SYNTH_DIR = Path(__file__).resolve().parents[1]
if str(SYNTH_DIR) not in sys.path:
    sys.path.insert(0, str(SYNTH_DIR))

from metrics import (  # noqa: E402
    compute_classification_metrics,
    compute_recovery_metrics,
    metric_direction,
)
from t_regs.manifolds import Steifel  # noqa: E402
from t_regs.models.regression.tucker_nn_bcd import TuckerRegressorBCD  # noqa: E402
from t_regs.models.glm.tucker_gmlm.tucker_gmlm import TuckerRegressor  # noqa: E402
from t_regs.solvers.manifold.rada import RADA_RGD  # noqa: E402


# Presets matching Variant 4 (strict) and Variant 5 (relaxed) from rada_fixes/README.md
RADA_PRESETS: Dict[str, Dict[str, Any]] = {
    "strict": {
        "bcd": {
            "max_it": 50,
            "min_gradient_norm": 1e-5,
            "max_time": 1800.0,
        },
        "rada": {
            "c1": 0.1,
            "max_it": 100,
            "Tk": 10,
            "max_line_search": 25,
            "rho": 1.5,
            "tau_1": 0.999,
            "tau_2": 0.9,
            "zeta": 1.0,
            "zeta_BB_min": 1e-10,
            "zeta_BB_max": 1e6,
            "eps": 1e-7,
            "eps_floor": 1e-12,
            "eps_anneal_factor": 0.1,
            "max_it_ceil": 400,
            "max_it_growth": 2,
            "c_ulp": 4.0,
            "max_time": 600.0,
            "max_function_evals": 400000,
            "verbosity": 0,
        },
        "lbfgs": {
            "max_iter": 300,
            "tolerance_grad": 1e-8,
            "tolerance_change": 1e-9,
            "line_search_fn": "strong_wolfe",
        },
    },
    "relaxed": {
        "bcd": {
            "max_it": 50,
            "min_gradient_norm": 1e-3,
            "max_time": 1800.0,
        },
        "rada": {
            "c1": 0.1,
            "max_it": 60,
            "Tk": 10,
            "max_line_search": 25,
            "rho": 1.5,
            "tau_1": 0.999,
            "tau_2": 0.9,
            "zeta": 1.0,
            "zeta_BB_min": 1e-10,
            "zeta_BB_max": 1e6,
            "eps": 1e-4,
            "eps_floor": 1e-5,
            "eps_anneal_factor": 0.1,
            "max_it_ceil": 60,
            "max_it_growth": 1,
            "c_ulp": 4.0,
            "max_time": 600.0,
            "max_function_evals": 400000,
            "verbosity": 0,
        },
        "lbfgs": {
            "max_iter": 300,
            "tolerance_grad": 1e-8,
            "tolerance_change": 1e-9,
            "line_search_fn": "strong_wolfe",
        },
    },
}


def get_solver_preset(preset: str = "relaxed") -> Dict[str, Dict[str, Any]]:
    if preset not in RADA_PRESETS:
        raise ValueError(f"Unknown solver preset '{preset}'. Choose from {list(RADA_PRESETS)}.")
    return deepcopy(RADA_PRESETS[preset])


def build_improved_tucker_bcd(
    feature_dims: Sequence[int],
    feature_ranks: Sequence[int],
    tau: float,
    ldas: Sequence[float],
    device: str = "cuda:0",
    preset: str = "relaxed",
    retraction: str = "qr",
    bcd_overrides: Optional[Dict[str, Any]] = None,
    rada_overrides: Optional[Dict[str, Any]] = None,
    lbfgs_overrides: Optional[Dict[str, Any]] = None,
    regression_type: str = "logistic",
    fit_intercept: bool = False,
    init_with_lbfgs_full_glm: bool = True,
    init_with_hosvd_of_grad: bool = False,
    verbosity: int = 0,
    log_verbosity: int = 1,
    seed: int = 0,
) -> TuckerRegressorBCD:
    """Instantiate improved TuckerRegressorBCD with QR Stiefel retraction & fixed RADA_RGD."""
    dims = tuple(int(d) for d in feature_dims)
    ranks = tuple(int(r) for r in feature_ranks)
    N = len(dims)
    ldas_list = [float(l) for l in ldas]

    cfg_pack = get_solver_preset(preset)
    bcd_cfg = {**cfg_pack["bcd"], **(bcd_overrides or {})}
    rada_base = {**cfg_pack["rada"], **(rada_overrides or {})}
    lbfgs_cfg = {**cfg_pack["lbfgs"], **(lbfgs_overrides or {})}

    manifolds = [
        Steifel(n=d, p=r, retraction=retraction, device=device, dtype=torch.float64)
        for d, r in zip(dims, ranks)
    ]
    regressor = TuckerRegressor(
        regression_type=regression_type,
        feature_dims=dims,
        feature_ranks=ranks,
        task_dims=(1,),
        task_ranks=(1,),
        feature_manifolds=manifolds,
        seed=seed,
    ).to(device=device, dtype=torch.float64)

    subproblem_solvers: Dict[str, RADA_RGD] = {}
    for mode in range(1, N + 1):
        lda = ldas_list[mode - 1]
        fd = dims[mode - 1]
        fr = ranks[mode - 1]
        rcfg = deepcopy(rada_base)
        rcfg["R"] = float(lda * (fd * fr) ** 0.5) if lda > 0.0 else 0.0
        if "beta1" not in rcfg:
            rcfg["beta1"] = 0.1 * fd * (fr ** 0.5)
        subproblem_solvers[f"U_{mode}"] = RADA_RGD(**rcfg)

    return TuckerRegressorBCD(
        tucker_regressor=regressor,
        tau=float(tau),
        ldas=ldas_list,
        thetas=[0.0] * N,
        Ds=None,
        Ls=[None] * N,
        min_gradient_norm=float(bcd_cfg["min_gradient_norm"]),
        max_it=int(bcd_cfg["max_it"]),
        max_time=float(bcd_cfg["max_time"]) if bcd_cfg.get("max_time") is not None else None,
        subproblem_solvers=subproblem_solvers,
        lbfgs_config=lbfgs_cfg,
        verbosity=verbosity,
        log_verbosity=log_verbosity,
        dataloader_cfg=None,
        init_with_hosvd_of_grad=bool(init_with_hosvd_of_grad),
        init_with_lbfgs_full_glm=bool(init_with_lbfgs_full_glm),
        transform_covariates=True,
        fit_intercept=bool(fit_intercept),
        device=device,
        dtype=torch.float64,
    )


@torch.no_grad()
def evaluate_fitted_tucker_bcd(
    model: TuckerRegressorBCD,
    X_tr: torch.Tensor,
    y_tr_np: np.ndarray,
    X_val: torch.Tensor,
    y_val_np: np.ndarray,
    X_test: torch.Tensor,
    y_test_np: np.ndarray,
    B_gt: Optional[np.ndarray],
    Us_gt: Optional[Sequence[np.ndarray]],
    support_threshold: float = 1e-3,
    nnz_tol: float = 1e-5,
) -> Dict[str, Any]:
    """Compute unified train/val/test classification, recovery, support, and iteration stats."""
    prob_tr = model.predict(X_tr).detach().cpu().numpy().ravel().astype(np.float64)
    prob_val = model.predict(X_val).detach().cpu().numpy().ravel().astype(np.float64)
    prob_test = model.predict(X_test).detach().cpu().numpy().ravel().astype(np.float64)

    tr_m = compute_classification_metrics(y_tr_np, prob_tr, prefix="train_")
    val_m = compute_classification_metrics(y_val_np, prob_val, prefix="val_")
    te_m = compute_classification_metrics(y_test_np, prob_test, prefix="test_")

    B_hat = model.tucker_regressor.expanded_form().detach().cpu().numpy().astype(np.float64)
    Us_hat = [u.detach().cpu().numpy().astype(np.float64) for u in model.tucker_regressor.Us]
    rec_m = compute_recovery_metrics(
        B_hat=B_hat,
        B_gt=B_gt,
        Us_hat=Us_hat,
        Us_gt=Us_gt,
        nnz_tol=nnz_tol,
        support_threshold=support_threshold,
    )

    iters_log = model.log.get("iterations", {}) if isinstance(model.log, dict) else {}
    n_iters = len(iters_log.get("iteration", []))
    iter_stats: Dict[str, Any] = {
        "n_bcd_iters": int(n_iters),
        "init_objective": float(iters_log["objective"][0]) if n_iters > 0 and "objective" in iters_log else float("nan"),
        "final_objective": float(iters_log["objective"][-1]) if n_iters > 0 and "objective" in iters_log else float("nan"),
        "final_grad_C": float(iters_log["grad_C"][-1]) if n_iters > 0 and "grad_C" in iters_log else float("nan"),
    }

    return {**tr_m, **val_m, **te_m, **rec_m, **iter_stats}


def fit_and_eval_candidate(
    split_data: Dict[str, Any],
    ranks: Sequence[int],
    tau: float,
    ldas: Sequence[float],
    device: str,
    seed: int,
    preset: str = "relaxed",
    retraction: str = "qr",
    support_threshold: float = 1e-3,
    bcd_overrides: Optional[Dict[str, Any]] = None,
    rada_overrides: Optional[Dict[str, Any]] = None,
    wandb_kwargs: Optional[Dict[str, Any]] = None,
) -> Tuple[TuckerRegressorBCD, Dict[str, Any], float]:
    """Build, fit on (X_tr, y_tr), and evaluate one candidate configuration."""
    X_tr = torch.as_tensor(split_data["X_tr"], device=device, dtype=torch.float64)
    y_tr = torch.as_tensor(split_data["y_tr"], device=device, dtype=torch.float64).reshape(-1, 1)
    X_val = torch.as_tensor(split_data["X_val"], device=device, dtype=torch.float64)
    y_val = torch.as_tensor(split_data["y_val"], device=device, dtype=torch.float64).reshape(-1, 1)
    X_test = torch.as_tensor(split_data["X_test"], device=device, dtype=torch.float64)

    y_tr_np = np.asarray(split_data["y_tr"], dtype=np.float64).ravel()
    y_val_np = np.asarray(split_data["y_val"], dtype=np.float64).ravel()
    y_test_np = np.asarray(split_data["y_test"], dtype=np.float64).ravel()

    model = build_improved_tucker_bcd(
        feature_dims=split_data["dims"],
        feature_ranks=ranks,
        tau=tau,
        ldas=ldas,
        device=device,
        preset=preset,
        retraction=retraction,
        bcd_overrides=bcd_overrides,
        rada_overrides=rada_overrides,
        verbosity=0,
        log_verbosity=1,
        seed=seed,
    )

    if device.startswith("cuda"):
        torch.cuda.synchronize(device)
    t0 = perf_counter()
    model.fit(X_tr, y_tr, X_val=X_val, y_val=y_val, seed=seed, wandb_kwargs=wandb_kwargs)
    if device.startswith("cuda"):
        torch.cuda.synchronize(device)
    elapsed = perf_counter() - t0

    metrics = evaluate_fitted_tucker_bcd(
        model=model,
        X_tr=X_tr,
        y_tr_np=y_tr_np,
        X_val=X_val,
        y_val_np=y_val_np,
        X_test=X_test,
        y_test_np=y_test_np,
        B_gt=split_data.get("B_gt"),
        Us_gt=split_data.get("Us_gt"),
        support_threshold=support_threshold,
    )
    return model, metrics, elapsed


def create_optuna_study(
    study_name: str,
    storage_dir: str | Path,
    selection_metric: str = "val_au_roc",
    seed: int = 0,
    overwrite: bool = False,
) -> optuna.Study:
    """Create or resume a local SQLite Optuna study with seeded TPESampler."""
    s_dir = Path(storage_dir)
    s_dir.mkdir(parents=True, exist_ok=True)
    db_path = s_dir / f"{study_name}.db"
    storage_url = f"sqlite:///{db_path}"

    if overwrite and db_path.exists():
        db_path.unlink()

    direction = "minimize" if metric_direction(selection_metric) == "min" else "maximize"
    sampler = optuna.samplers.TPESampler(seed=int(seed))
    return optuna.create_study(
        study_name=study_name,
        storage=storage_url,
        direction=direction,
        sampler=sampler,
        load_if_exists=True,
    )


def load_best_ranks_from_rt_study(
    storage_dir: str | Path,
    cardinality: int,
    seed: int,
    n_train: int,
    study_prefix: str = "RT-GMLM",
) -> Tuple[int, int, int]:
    """Load best_ranks saved by tune_rt_gmlm.py in its SQLite Optuna study."""
    study_name = f"{study_prefix}_c{cardinality}_s{seed}_n{n_train}"
    db_path = Path(storage_dir) / f"{study_name}.db"
    if not db_path.is_file():
        raise FileNotFoundError(
            f"RT-GMLM Optuna study DB not found at {db_path}. "
            "Run tune_rt_gmlm.py first or pass --ranks explicitly."
        )
    study = optuna.load_study(study_name=study_name, storage=f"sqlite:///{db_path}")
    if "best_ranks" in study.user_attrs:
        return tuple(int(r) for r in study.user_attrs["best_ranks"])
    bp = study.best_trial.params
    return (int(bp["rank_1"]), int(bp["rank_2"]), int(bp["rank_3"]))


def append_result_row(row: Dict[str, Any], csv_path: Path) -> None:
    """Append a single evaluation row to CSV with strict column alignment."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([row])
    if not csv_path.exists() or os.stat(csv_path).st_size == 0:
        df.to_csv(csv_path, mode="w", index=False)
        return
    existing_header = pd.read_csv(csv_path, nrows=0).columns.tolist()
    combined = list(existing_header)
    for col in df.columns:
        if col not in combined:
            combined.append(col)
    if combined != existing_header:
        existing_df = pd.read_csv(csv_path)
        pd.concat([existing_df, df], ignore_index=True).to_csv(csv_path, index=False)
    else:
        df.reindex(columns=existing_header).to_csv(csv_path, mode="a", index=False, header=False)


def log_optuna_trial_wandb(
    wandb_project: Optional[str],
    group: str,
    run_name: str,
    tags: Sequence[str],
    config: Dict[str, Any],
    metrics: Dict[str, Any],
) -> None:
    """Log a completed Optuna trial summary to WandB if enabled."""
    if not wandb_project or os.environ.get("WANDB_MODE", "") == "disabled":
        return
    run = wandb.init(
        project=wandb_project,
        group=group,
        name=run_name,
        tags=list(tags),
        config=config,
        reinit="create_new",
    )
    numeric = {
        k: v
        for k, v in metrics.items()
        if isinstance(v, (int, float, np.floating, np.integer)) and np.isfinite(v)
    }
    run.log(numeric)
    for k, v in numeric.items():
        run.summary[k] = v
    run.finish()
