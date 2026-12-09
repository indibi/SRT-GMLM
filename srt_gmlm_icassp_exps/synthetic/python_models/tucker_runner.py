"""Refactored v2 SRT-GMLM (TuckerRegressorBCD) runner with unified metrics & rank search.

Consumes precomputed (X_tr, y_tr, X_val, y_val, X_test, y_test) splits from data/synthetic/eg1/
and executes:
  1. Tucker: unregularized (tau=0, ldas=0), sweeping ``ranks_candidates`` (isotropic or oracle).
  2. RidgeTucker: fixed best_ranks from Stage 1, sweeping ``tau_range``.
  3. SparseRidgeTucker-{m}: fixed best_ranks and best_tau, sequentially sweeping each mode m
     whose ``ldas_ranges[m-1]`` contains non-zero candidates (skipping dense modes like [0.0]).

Supports configurable ``selection_metric`` (``val_au_roc``, ``val_score``, ``val_loss``) and
computes all classification, coefficient/subspace recovery, and factor row support recovery
metrics via ``metrics.py``.
"""

from __future__ import annotations

from copy import deepcopy
from time import perf_counter
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import torch
import wandb

from metrics import (
    compute_classification_metrics,
    compute_recovery_metrics,
    is_better_metric,
)
from t_regs.manifolds import Steifel
from t_regs.models.regression.tucker_nn_bcd import TuckerRegressorBCD
from t_regs.models.glm.tucker_gmlm.tucker_gmlm import TuckerRegressor
from t_regs.solvers.manifold.rada import RADA_RGD


def build_tucker_bcd_model(
    feature_dims: Sequence[int],
    feature_ranks: Sequence[int],
    tau: float,
    ldas: Sequence[float],
    device: str,
    rada_cfg: Dict[str, Any],
    lbfgs_config: Dict[str, Any],
    regression_type: str = "logistic",
    max_it: int = 90,
    max_time: float = 3500.0,
    min_gradient_norm: float = 1e-5,
    init_with_hosvd_of_grad: bool = False,
    init_with_lbfgs_full_glm: bool = True,
    fit_intercept: bool = False,
    verbosity: int = 0,
    seed: int = 0,
) -> TuckerRegressorBCD:
    """Instantiate a clean TuckerRegressorBCD model on the target device."""
    dims = tuple(int(d) for d in feature_dims)
    ranks = tuple(int(r) for r in feature_ranks)
    N = len(dims)
    ldas_list = [float(l) for l in ldas]

    manifolds = [
        Steifel(n=d, p=r, device=device, dtype=torch.float64)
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
        cfg = deepcopy(rada_cfg)
        cfg["R"] = float(lda * (fd * fr) ** 0.5) if lda != 0.0 else 0.0
        if "beta1" not in cfg:
            cfg["beta1"] = 0.1 * fd * (fr ** 0.5)
        if "verbosity" not in cfg:
            cfg["verbosity"] = max(0, verbosity - 1)
        subproblem_solvers[f"U_{mode}"] = RADA_RGD(**cfg)

    return TuckerRegressorBCD(
        tucker_regressor=regressor,
        tau=float(tau),
        ldas=ldas_list,
        thetas=[0.0] * N,
        Ds=None,
        Ls=[None] * N,
        min_gradient_norm=float(min_gradient_norm),
        max_it=int(max_it),
        max_time=float(max_time) if max_time is not None else None,
        subproblem_solvers=subproblem_solvers,
        lbfgs_config=dict(lbfgs_config),
        verbosity=verbosity,
        log_verbosity=1,
        dataloader_cfg=None,
        init_with_hosvd_of_grad=bool(init_with_hosvd_of_grad),
        init_with_lbfgs_full_glm=bool(init_with_lbfgs_full_glm),
        transform_covariates=True,
        fit_intercept=bool(fit_intercept),
        device=device,
        dtype=torch.float64,
    )


@torch.no_grad()
def _predict_probs(model: TuckerRegressorBCD, X: torch.Tensor) -> np.ndarray:
    """Return predicted class-1 probabilities as a 1D float64 numpy array."""
    return model.predict(X).detach().cpu().numpy().ravel().astype(np.float64)


def _evaluate_tucker_model(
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
) -> Dict[str, float]:
    """Compute unified train/val/test classification + recovery + support metrics."""
    prob_tr = _predict_probs(model, X_tr)
    prob_val = _predict_probs(model, X_val)
    prob_test = _predict_probs(model, X_test)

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

    return {**tr_m, **val_m, **te_m, **rec_m}


def _dedupe_sorted(vals: Sequence[float]) -> List[float]:
    """Deduplicate and sort float grid values while preserving exact 0.0."""
    return sorted({float(v) for v in vals})


def expected_tucker_model_names(ldas_ranges: Sequence[Sequence[float]]) -> List[str]:
    """Return exact Model names that run_tucker_v2 will emit for checkpointing."""
    names = ["Tucker", "RidgeTucker"]
    for m, grid in enumerate(ldas_ranges, start=1):
        unique_nz = [float(v) for v in grid if float(v) > 0.0]
        if unique_nz:
            names.append(f"SparseRidgeTucker-{m}")
    return names


def run_tucker_v2(
    split_data: Dict[str, Any],
    model_cfg: Dict[str, Any],
    control_vars: Dict[str, Any],
    device: str = "cuda:0",
    selection_metric: str = "val_au_roc",
    support_threshold: float = 1e-3,
    wandb_kwargs: Optional[Dict[str, Any]] = None,
) -> pd.DataFrame:
    """Run Stage 1 (Tucker) -> Stage 2 (RidgeTucker) -> Stage 3 (SparseRidgeTucker) on a precomputed split."""
    seed = int(control_vars.get("seed", 0))
    dims = split_data["dims"]
    N = len(dims)

    X_tr = torch.as_tensor(split_data["X_tr"], device=device, dtype=torch.float64)
    y_tr = torch.as_tensor(split_data["y_tr"], device=device, dtype=torch.float64).reshape(-1, 1)
    X_val = torch.as_tensor(split_data["X_val"], device=device, dtype=torch.float64)
    y_val = torch.as_tensor(split_data["y_val"], device=device, dtype=torch.float64).reshape(-1, 1)
    X_test = torch.as_tensor(split_data["X_test"], device=device, dtype=torch.float64)

    y_tr_np = np.asarray(split_data["y_tr"], dtype=np.float64).ravel()
    y_val_np = np.asarray(split_data["y_val"], dtype=np.float64).ravel()
    y_test_np = np.asarray(split_data["y_test"], dtype=np.float64).ravel()
    B_gt = split_data.get("B_gt")
    Us_gt = split_data.get("Us_gt")

    # Hyperparameter grids & solver configs
    ranks_candidates = [
        tuple(int(r) for r in rc)
        for rc in model_cfg.get("ranks_candidates", [list(split_data["ranks"])])
    ]
    tau_range = _dedupe_sorted(model_cfg.get("tau_range", [1e-4, 1e-2, 1e-1]))
    raw_ldas_ranges = model_cfg.get("ldas_ranges", [[0.0] for _ in range(N)])
    ldas_ranges = [_dedupe_sorted(r) for r in raw_ldas_ranges]

    rada_cfg = dict(model_cfg.get("rada_cfg", {}))
    lbfgs_cfg = dict(model_cfg.get("lbfgs_config", {}))
    bcd_cfg = dict(model_cfg.get("bcd_cfg", {}))
    verbosity = int(model_cfg.get("verbosity", 1))
    zero_ldas = [0.0] * N

    rows: List[Dict[str, Any]] = []

    def _fit_one(ranks: Sequence[int], tau: float, ldas: Sequence[float], tag: str):
        model = build_tucker_bcd_model(
            feature_dims=dims,
            feature_ranks=ranks,
            tau=tau,
            ldas=ldas,
            device=device,
            rada_cfg=rada_cfg,
            lbfgs_config=lbfgs_cfg,
            regression_type=str(bcd_cfg.get("regression_type", "logistic")),
            max_it=int(bcd_cfg.get("max_it", 90)),
            max_time=float(bcd_cfg.get("max_time", 3500.0)),
            min_gradient_norm=float(bcd_cfg.get("min_gradient_norm", 1e-5)),
            init_with_hosvd_of_grad=bool(bcd_cfg.get("init_with_hosvd_of_grad", False)),
            init_with_lbfgs_full_glm=bool(bcd_cfg.get("init_with_lbfgs_full_glm", True)),
            fit_intercept=bool(bcd_cfg.get("fit_intercept", False)),
            verbosity=0,
            seed=seed,
        )
        run_wandb = None
        if wandb_kwargs is not None:
            run_wandb = deepcopy(wandb_kwargs)
            run_wandb["name"] = f"{wandb_kwargs['name']}-{tag}"
            tags = list(run_wandb.get("tags", []))
            if "lv3" not in tags:
                tags.append("lv3")
            run_wandb["tags"] = tags
        model.fit(X_tr, y_tr, X_val=X_val, y_val=y_val, seed=seed, wandb_kwargs=run_wandb)
        metrics = _evaluate_tucker_model(
            model=model,
            X_tr=X_tr,
            y_tr_np=y_tr_np,
            X_val=X_val,
            y_val_np=y_val_np,
            X_test=X_test,
            y_test_np=y_test_np,
            B_gt=B_gt,
            Us_gt=Us_gt,
            support_threshold=support_threshold,
        )
        return model, metrics

    def _make_row(
        model_name: str,
        ranks: Sequence[int],
        tau: float,
        ldas: Sequence[float],
        metrics: Dict[str, float],
        elapsed: float,
    ) -> Dict[str, Any]:
        return {
            **control_vars,
            "Model": model_name,
            "selection_metric": selection_metric,
            "support_threshold": float(support_threshold),
            **{f"rank_{i+1}": int(ranks[i]) for i in range(N)},
            "cp_rank": np.nan,
            "tau": float(tau),
            **{f"lda_{i+1}": float(ldas[i]) for i in range(N)},
            "best_C": np.nan,
            "time": float(elapsed),
            **metrics,
        }

    # =========================================================================
    # Stage 1: Unregularized Tucker (with isotropic/configured rank search)
    # =========================================================================
    if verbosity >= 1:
        print(f"[SRT-GMLM v2] Stage 1/3: Tucker ({len(ranks_candidates)} rank candidate(s))...")
    t0 = perf_counter()
    best_ranks = ranks_candidates[0]
    best_tucker_val = float("nan")
    best_tucker_metrics: Dict[str, float] = {}

    for r_idx, cand_ranks in enumerate(ranks_candidates):
        _, m = _fit_one(cand_ranks, tau=0.0, ldas=zero_ldas, tag=f"Tucker-r{r_idx}")
        val_score = m.get(selection_metric, float("nan"))
        if is_better_metric(val_score, best_tucker_val, selection_metric):
            best_tucker_val = val_score
            best_ranks = cand_ranks
            best_tucker_metrics = m

    t_tucker = perf_counter() - t0
    rows.append(_make_row("Tucker", best_ranks, 0.0, zero_ldas, best_tucker_metrics, t_tucker))
    if verbosity >= 1:
        print(
            f"  -> Tucker best ranks={best_ranks}: {selection_metric}={best_tucker_val:.4f}, "
            f"test_au_roc={best_tucker_metrics.get('test_au_roc', np.nan):.4f}, "
            f"test_score={best_tucker_metrics.get('test_score', np.nan):.4f} ({t_tucker:.1f}s)"
        )

    # =========================================================================
    # Stage 2: Core Ridge Path (RidgeTucker) at best_ranks
    # =========================================================================
    if verbosity >= 1:
        print(f"[SRT-GMLM v2] Stage 2/3: RidgeTucker ({len(tau_range)} tau values, ranks={best_ranks})...")
    t0 = perf_counter()
    best_tau = float(tau_range[0])
    best_ridge_val = float("nan")
    best_ridge_metrics: Dict[str, float] = {}

    for t_idx, tau in enumerate(tau_range):
        _, m = _fit_one(best_ranks, tau=tau, ldas=zero_ldas, tag=f"RidgeTucker-tau{t_idx}")
        val_score = m.get(selection_metric, float("nan"))
        if is_better_metric(val_score, best_ridge_val, selection_metric):
            best_ridge_val = val_score
            best_tau = float(tau)
            best_ridge_metrics = m

    t_ridge = perf_counter() - t0
    rows.append(_make_row("RidgeTucker", best_ranks, best_tau, zero_ldas, best_ridge_metrics, t_ridge))
    if verbosity >= 1:
        print(
            f"  -> RidgeTucker best tau={best_tau:g}: {selection_metric}={best_ridge_val:.4f}, "
            f"test_au_roc={best_ridge_metrics.get('test_au_roc', np.nan):.4f}, "
            f"test_score={best_ridge_metrics.get('test_score', np.nan):.4f} ({t_ridge:.1f}s)"
        )

    # =========================================================================
    # Stage 3: Sequential Factor Sparsity Search (SparseRidgeTucker-m)
    # Skips any mode whose ldas_ranges[m-1] has no positive candidates (e.g. [0.0]).
    # =========================================================================
    current_ldas = [0.0] * N
    for mode_idx in range(N):
        mode_num = mode_idx + 1
        lda_grid = ldas_ranges[mode_idx]
        if not any(v > 0.0 for v in lda_grid):
            if verbosity >= 1:
                print(f"[SRT-GMLM v2] Stage 3.{mode_num}/{N}: Skipping mode {mode_num} (dense, lda={lda_grid}).")
            continue

        if verbosity >= 1:
            print(
                f"[SRT-GMLM v2] Stage 3.{mode_num}/{N}: SparseRidgeTucker-{mode_num} "
                f"({len(lda_grid)} unique sorted lda values)..."
            )
        t0 = perf_counter()
        best_lda = float(lda_grid[0])
        best_sp_val = float("nan")
        best_sp_metrics: Dict[str, float] = {}

        for l_idx, lda in enumerate(lda_grid):
            eval_ldas = list(current_ldas)
            eval_ldas[mode_idx] = float(lda)
            _, m = _fit_one(
                best_ranks,
                tau=best_tau,
                ldas=eval_ldas,
                tag=f"SparseRidgeTucker-{mode_num}-lda{l_idx}",
            )
            val_score = m.get(selection_metric, float("nan"))
            if is_better_metric(val_score, best_sp_val, selection_metric):
                best_sp_val = val_score
                best_lda = float(lda)
                best_sp_metrics = m

        current_ldas[mode_idx] = best_lda
        t_sp = perf_counter() - t0
        model_tag = f"SparseRidgeTucker-{mode_num}"
        rows.append(_make_row(model_tag, best_ranks, best_tau, list(current_ldas), best_sp_metrics, t_sp))
        if verbosity >= 1:
            print(
                f"  -> {model_tag} best lda_{mode_num}={best_lda:g}: {selection_metric}={best_sp_val:.4f}, "
                f"test_au_roc={best_sp_metrics.get('test_au_roc', np.nan):.4f}, "
                f"supp_f1={best_sp_metrics.get('mean_sparse_supp_f1', np.nan):.4f} ({t_sp:.1f}s)"
            )

    df = pd.DataFrame(rows)

    # Optional summary upload to WandB
    if wandb_kwargs is not None:
        try:
            s_kwargs = deepcopy(wandb_kwargs)
            s_kwargs["name"] = f"{wandb_kwargs['name']}-summary"
            s_run = wandb.init(**s_kwargs)
            s_run.log({"summary_table": wandb.Table(dataframe=df)})
            s_run.finish()
        except Exception:
            pass

    return df
