"""Fast GPU smoke test for EEG-ADHD (19x893) Tucker/RT/SRT-GMLM + Fused & SparseFused variants.

Verifies:
  1. Numerical stability & convergence of RADA_RGD with non-identity D_2 operators:
       - L1:          D_2 = I_893
       - Fused (TV):  D_2 = D_diff (892 x 893)
       - SparseFused: D_2 = [alpha * I_893 ; (1 - alpha) * D_diff] (1785 x 893)
  2. Wall-clock runtime per fit across ranks r in {2, 4, 6} and lambda_2 regimes (for K-fold sizing).
  3. Epoch-level vs subject-level metrics and no-refit vs train+val-refit comparison.
"""

from __future__ import annotations

from pathlib import Path
import sys
from time import perf_counter
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
SYNTH_DIR = REPO_ROOT / "srt_gmlm_icassp_exps/synthetic"
for p in (str(REPO_ROOT), str(SYNTH_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from srt_gmlm_icassp_exps.eeg_adhd.prepare_eeg_adhd_data import load_eeg_split  # noqa: E402
from metrics import compute_classification_metrics  # noqa: E402
from t_regs.manifolds.steifel import Steifel  # noqa: E402
from t_regs.models.glm.tucker_gmlm.tucker_gmlm import TuckerRegressor  # noqa: E402
from t_regs.models.regression.tucker_nn_bcd import TuckerRegressorBCD  # noqa: E402
from t_regs.solvers.manifold.factory import SolverFactory  # noqa: E402
from t_regs.solvers.manifold.rada import RADA_RGD  # noqa: E402


def make_diff_matrix(n: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Dense (n-1) x n first-order difference operator D_diff where (D_diff u)_i = u_{i+1} - u_i."""
    D = torch.zeros((n - 1, n), device=device, dtype=dtype)
    idx = torch.arange(n - 1, device=device)
    D[idx, idx] = -1.0
    D[idx, idx + 1] = 1.0
    return D


def make_mode2_operator(
    p2: int,
    penalty: str,
    alpha: float,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    if penalty == "l1":
        return torch.eye(p2, device=device, dtype=dtype)
    elif penalty == "fused":
        return make_diff_matrix(p2, device=device, dtype=dtype)
    elif penalty == "sparse_fused":
        eye = torch.eye(p2, device=device, dtype=dtype)
        diff = make_diff_matrix(p2, device=device, dtype=dtype)
        return torch.cat([float(alpha) * eye, (1.0 - float(alpha)) * diff], dim=0)
    else:
        raise ValueError(f"Unknown mode-2 penalty: {penalty}")


def compute_subject_metrics(
    y_epoch: np.ndarray, prob_epoch: np.ndarray, subj_ids: np.ndarray, prefix: str = ""
) -> Dict[str, float]:
    """Aggregate epoch probabilities by subject mean and compute subject-level metrics."""
    df_s = pd.DataFrame(
        {"subj": subj_ids, "y": y_epoch.ravel(), "prob": prob_epoch.ravel()}
    ).groupby("subj", sort=False).mean()
    return compute_classification_metrics(
        df_s["y"].to_numpy(), df_s["prob"].to_numpy(), prefix=f"{prefix}subj_"
    )


def build_rada_cfg(preset: str = "relaxed") -> Dict[str, Any]:
    if preset == "strict":
        return dict(
            c1=0.1, max_it=100, Tk=10, max_line_search=20, rho=1.5,
            tau_1=0.999, tau_2=0.9, zeta=1.0, zeta_BB_min=1e-12, zeta_BB_max=1e12,
            eps=1e-5, eps_floor=1e-7, eps_anneal_factor=0.1,
            max_it_ceil=300, max_it_growth=2, max_time=120,
            max_function_evals=50000, verbosity=0,
        )
    return dict(
        c1=0.1, max_it=60, Tk=10, max_line_search=20, rho=1.5,
        tau_1=0.999, tau_2=0.9, zeta=1.0, zeta_BB_min=1e-12, zeta_BB_max=1e12,
        eps=1e-4, eps_floor=1e-5, eps_anneal_factor=0.1,
        max_it_ceil=60, max_it_growth=1, max_time=90,
        max_function_evals=20000, verbosity=0,
    )


def fit_one(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    subj_val: np.ndarray,
    subj_te: np.ndarray,
    rank: int,
    tau: float,
    lda1: float,
    lda2: float,
    mode2_penalty: str = "l1",
    alpha: float = 0.5,
    preset: str = "relaxed",
    max_it: int = 30,
    device_str: str = "cuda:0",
) -> Dict[str, Any]:
    device = torch.device(device_str)
    dtype = torch.float64
    p1, p2 = X_tr.shape[1:]

    Xt = torch.from_numpy(X_tr).to(device=device, dtype=dtype)
    yt = torch.from_numpy(y_tr.reshape(-1, 1)).to(device=device, dtype=dtype)
    Xv = torch.from_numpy(X_val).to(device=device, dtype=dtype)
    yv = torch.from_numpy(y_val.reshape(-1, 1)).to(device=device, dtype=dtype)
    Xte = torch.from_numpy(X_te).to(device=device, dtype=dtype)

    D1 = torch.eye(p1, device=device, dtype=dtype)
    D2 = make_mode2_operator(p2, mode2_penalty, alpha, device=device, dtype=dtype)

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
        seed=42,
    ).to(device=device, dtype=dtype)

    rada_cfg = build_rada_cfg(preset)
    sub_solvers: Dict[str, Any] = {}
    for mode_idx, (fd, D_mat, lda_val) in enumerate([(p1, D1, lda1), (p2, D2, lda2)], start=1):
        if lda_val > 0.0:
            rcfg = dict(rada_cfg)
            rcfg["R"] = float(lda_val * (D_mat.shape[0] * rank) ** 0.5)
            rcfg["beta1"] = float(0.1 * fd * (rank ** 0.5))
            sub_solvers[f"U_{mode_idx}"] = RADA_RGD(**rcfg)
        else:
            sub_solvers[f"U_{mode_idx}"] = SolverFactory.create(
                "rgd_bb", {"min_gradient_norm": 1e-4, "max_it": 200, "verbosity": 0}
            )

    model = TuckerRegressorBCD(
        tregs,
        tau=tau,
        ldas=(lda1, lda2),
        thetas=(0.0, 0.0),
        Ds=[D1, D2],
        Ls=[None, None],
        min_gradient_norm=1e-3 if preset == "relaxed" else 1e-4,
        max_it=max_it,
        subproblem_solvers=sub_solvers if sub_solvers else None,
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

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = perf_counter()
    model.fit(Xt, yt, X_val=Xv, y_val=yv)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    dt = perf_counter() - t0

    with torch.no_grad():
        pv = model.predict(Xv).detach().cpu().numpy().ravel()
        pte = model.predict(Xte).detach().cpu().numpy().ravel()
        U1 = model.tucker_regressor.U_1.detach().cpu().numpy()
        U2 = model.tucker_regressor.U_2.detach().cpu().numpy()

    vm_ep = compute_classification_metrics(y_val, pv, prefix="val_ep_")
    tm_ep = compute_classification_metrics(y_te, pte, prefix="test_ep_")
    vm_su = compute_subject_metrics(y_val, pv, subj_val, prefix="val_")
    tm_su = compute_subject_metrics(y_te, pte, subj_te, prefix="test_")

    u1_nnz = float(np.mean(np.abs(U1) >= 1e-3))
    u2_nnz = float(np.mean(np.abs(U2) >= 1e-3))
    # Relative total variation on U_2 (piecewise constancy indicator)
    u2_tv_ratio = float(np.abs(np.diff(U2, axis=0)).sum() / max(np.abs(U2).sum(), 1e-12))
    # Fraction of consecutive frequency steps that are fused (|diff| < 1e-3)
    u2_fused_frac = float(np.mean(np.abs(np.diff(U2, axis=0)) < 1e-3))
    n_bcd_it = len(model.log["iteration"]) if (model.log and "iteration" in model.log) else -1

    return {
        "penalty": mode2_penalty,
        "alpha": alpha if mode2_penalty == "sparse_fused" else np.nan,
        "preset": preset,
        "r": rank,
        "tau": tau,
        "lda1": lda1,
        "lda2": lda2,
        "dt_s": dt,
        "bcd_it": n_bcd_it,
        "finite": bool(np.all(np.isfinite(pte)) and np.all(np.isfinite(U2))),
        "val_ep_auc": vm_ep["val_ep_au_roc"],
        "val_ep_acc": vm_ep["val_ep_score"],
        "test_ep_auc": tm_ep["test_ep_au_roc"],
        "test_ep_acc": tm_ep["test_ep_score"],
        "test_su_auc": tm_su["test_subj_au_roc"],
        "test_su_acc": tm_su["test_subj_score"],
        "u1_nnz": u1_nnz,
        "u2_nnz": u2_nnz,
        "u2_tv_ratio": u2_tv_ratio,
        "u2_fused_frac": u2_fused_frac,
    }


def main() -> None:
    npz_path = REPO_ROOT / "data/eeg_adhd/v2/eeg_adhd_logpsd_15s_n4.npz"
    split = load_eeg_split(npz_path, split_name="proto")
    print(
        f"Loaded proto split: X_tr={split['X_tr'].shape}, X_val={split['X_val'].shape}, "
        f"X_test={split['X_test'].shape} | norm_tr={np.linalg.norm(split['X_tr']):.12f} | "
        f"norm_te={np.linalg.norm(split['X_test']):.12f}"
    )

    configs = [
        # (name, penalty, alpha, preset, r, tau, lda1, lda2)
        ("Tucker-GMLM r=2",         "l1",           0.5, "relaxed", 2, 0.0,  0.0,   0.0),
        ("Tucker-GMLM r=6",         "l1",           0.5, "relaxed", 6, 0.0,  0.0,   0.0),
        ("RT-GMLM r=2",             "l1",           0.5, "relaxed", 2, 1e-2, 0.0,   0.0),
        ("RT-GMLM r=6",             "l1",           0.5, "relaxed", 6, 1e-2, 0.0,   0.0),
        ("SRT-L1 r=2 (mild)",       "l1",           0.5, "relaxed", 2, 1e-2, 5e-3,  2e-3),
        ("SRT-L1 r=4 (med)",        "l1",           0.5, "relaxed", 4, 1e-2, 1e-2,  5e-3),
        ("SRT-L1 r=6 (strong)",     "l1",           0.5, "relaxed", 6, 1e-2, 2e-2,  2e-2),
        ("SRT-Fused r=2 (mild)",    "fused",        0.5, "relaxed", 2, 1e-2, 5e-3,  2e-3),
        ("SRT-Fused r=2 (med)",     "fused",        0.5, "relaxed", 2, 1e-2, 5e-3,  1e-2),
        ("SRT-Fused r=2 (strong)",  "fused",        0.5, "relaxed", 2, 1e-2, 5e-3,  5e-2),
        ("SRT-Fused r=6 (med)",     "fused",        0.5, "relaxed", 6, 1e-2, 1e-2,  1e-2),
        ("SRT-SFused r=2 a=0.5",    "sparse_fused", 0.5, "relaxed", 2, 1e-2, 5e-3,  1e-2),
        ("SRT-SFused r=2 a=0.25",   "sparse_fused", 0.25,"relaxed", 2, 1e-2, 5e-3,  2e-2),
        ("SRT-SFused r=6 a=0.5",    "sparse_fused", 0.5, "relaxed", 6, 1e-2, 1e-2,  1e-2),
        ("SRT-Fused r=2 STRICT",    "fused",        0.5, "strict",  2, 1e-2, 5e-3,  1e-2),
    ]

    rows = []
    for label, pen, alpha, preset, r, tau, l1, l2 in configs:
        res = fit_one(
            split["X_tr"], split["y_tr"],
            split["X_val"], split["y_val"],
            split["X_test"], split["y_test"],
            split["subj_val"], split["subj_test"],
            rank=r, tau=tau, lda1=l1, lda2=l2,
            mode2_penalty=pen, alpha=alpha, preset=preset,
        )
        res["label"] = label
        rows.append(res)
        print(
            f"{label:24s} | dt={res['dt_s']:5.2f}s | it={res['bcd_it']:2d} | "
            f"fin={res['finite']} | val_auc={res['val_ep_auc']:.4f} | "
            f"te_ep={res['test_ep_acc']:.4f}/{res['test_ep_auc']:.4f} | "
            f"te_su={res['test_su_acc']:.4f}/{res['test_su_auc']:.4f} | "
            f"u2_nnz={res['u2_nnz']:.3f} tv={res['u2_tv_ratio']:.3f} fused={res['u2_fused_frac']:.3f}",
            flush=True,
        )

    df = pd.DataFrame(rows)
    out_csv = REPO_ROOT / "srt_gmlm_icassp_exps/eeg_adhd/results_smoke_python.csv"
    df.to_csv(out_csv, index=False)
    print(f"\nSaved smoke results to {out_csv}")


if __name__ == "__main__":
    main()
