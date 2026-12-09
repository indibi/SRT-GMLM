"""Collect MATLAB TensorReg raw .mat outputs and compute unified metrics via metrics.py.

Reads all ``results/v2/matlab_raw/eg1_c{c}_s*_n*.mat`` files produced by
``run_tensorreg_eg1.m``, loads ground-truth labels & factors from
``data/synthetic/eg1/tasks/eg1_c{c}_seed{s}.npz``, evaluates all classification,
estimation, and rotation-invariant mode-wise factor row support recovery metrics using
the exact same ``metrics.py`` as Python models, and writes tidy CSVs.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from scipy.io import loadmat

SYNTH_DIR = Path(__file__).resolve().parents[1]
if str(SYNTH_DIR) not in sys.path:
    sys.path.insert(0, str(SYNTH_DIR))

from generate_data import resolve_data_dir  # noqa: E402
from metrics import compute_classification_metrics, compute_recovery_metrics  # noqa: E402

MODEL_FIELDS = ("CP_GLM", "Sparse_CP_GLM", "TuckerReg")


def collect_for_cardinality(
    data_dir: str | Path,
    raw_dir: str | Path,
    out_csv: str | Path,
    cardinality: int,
    support_threshold: float = 1e-3,
    nnz_tol: float = 1e-5,
) -> pd.DataFrame:
    data_base = resolve_data_dir(data_dir)
    raw_base = Path(raw_dir)
    mat_files = sorted(raw_base.glob(f"eg1_c{cardinality}_s*_n*.mat"))

    rows: List[Dict[str, Any]] = []
    for mf in mat_files:
        payload = loadmat(str(mf), squeeze_me=True, struct_as_record=False)
        res = payload["results"]
        seed = int(res.seed)
        n_train = int(res.n_train)
        sel_metric = str(res.selection_metric)

        task_path = data_base / "tasks" / f"eg1_c{cardinality}_seed{seed}.npz"
        with np.load(task_path) as task_npz:
            y_pool = np.asarray(task_npz["y_train_pool"][:n_train], dtype=np.float64)
            y_test = np.asarray(task_npz["y_test"], dtype=np.float64)
            tr_idx = np.asarray(task_npz[f"train_idx_n{n_train}"], dtype=np.int64)
            va_idx = np.asarray(task_npz[f"val_idx_n{n_train}"], dtype=np.int64)
            y_tr = y_pool[tr_idx]
            y_val = y_pool[va_idx]
            B_gt = np.asarray(task_npz["B_gt"], dtype=np.float64)
            Us_gt = [np.asarray(task_npz[f"U_{m}_gt"], dtype=np.float64) for m in (1, 2, 3)]

        for field in MODEL_FIELDS:
            if not hasattr(res, field):
                continue
            m_res = getattr(res, field)

            prob_tr = np.asarray(m_res.train_prob, dtype=np.float64).ravel()
            prob_val = np.asarray(m_res.val_prob, dtype=np.float64).ravel()
            prob_test = np.asarray(m_res.test_prob, dtype=np.float64).ravel()

            tr_m = compute_classification_metrics(y_tr, prob_tr, prefix="train_")
            val_m = compute_classification_metrics(y_val, prob_val, prefix="val_")
            te_m = compute_classification_metrics(y_test, prob_test, prefix="test_")

            B_hat = np.asarray(m_res.B_hat, dtype=np.float64)
            Us_hat = [
                np.asarray(m_res.U_1, dtype=np.float64),
                np.asarray(m_res.U_2, dtype=np.float64),
                np.asarray(m_res.U_3, dtype=np.float64),
            ]
            rec_m = compute_recovery_metrics(
                B_hat=B_hat,
                B_gt=B_gt,
                Us_hat=Us_hat,
                Us_gt=Us_gt,
                nnz_tol=nnz_tol,
                support_threshold=support_threshold,
            )

            best_lda = float(m_res.best_lda)
            row: Dict[str, Any] = {
                "seed": seed,
                "n_train": n_train,
                "cardinality": int(cardinality),
                "Model": str(m_res.model_name),
                "selection_metric": sel_metric,
                "support_threshold": float(support_threshold),
                "rank_1": float(m_res.rank_1),
                "rank_2": float(m_res.rank_2),
                "rank_3": float(m_res.rank_3),
                "cp_rank": float(m_res.cp_rank),
                "tau": 0.0,
                "lda_1": best_lda,
                "lda_2": best_lda,
                "lda_3": best_lda,
                "best_C": np.nan,
                "time": float(m_res.time),
                **tr_m,
                **val_m,
                **te_m,
                **rec_m,
            }
            rows.append(row)

    df = pd.DataFrame(rows)
    if len(df) > 0:
        df = df.sort_values(["seed", "n_train", "Model"]).reset_index(drop=True)
        out_path = Path(out_csv)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_path, index=False)
        print(f"[Collected] c={cardinality}: {len(df)} rows written to {out_path}")
    else:
        print(f"[Warn] No raw MATLAB .mat files found for c={cardinality} in {raw_base}")
    return df


def main():
    parser = argparse.ArgumentParser(description="Collect MATLAB TensorReg outputs into unified CSVs.")
    parser.add_argument("--data-dir", type=str, default="data/synthetic/eg1")
    parser.add_argument("--raw-dir", type=str, default=str(SYNTH_DIR / "results/v2/matlab_raw"))
    parser.add_argument("--out-dir", type=str, default=str(SYNTH_DIR / "results/v2"))
    parser.add_argument("--cardinalities", type=str, default="4,8,16")
    parser.add_argument("--support-threshold", type=float, default=1e-3)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    for c_str in args.cardinalities.split(","):
        c = int(c_str.strip())
        collect_for_cardinality(
            data_dir=args.data_dir,
            raw_dir=args.raw_dir,
            out_csv=out_dir / f"eg1-spltr_logreg_c{c}_v2_matlab.csv",
            cardinality=c,
            support_threshold=args.support_threshold,
        )


if __name__ == "__main__":
    main()
