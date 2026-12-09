"""Unified results collector for EEG-ADHD v2 Nested 5x3 CV (Python Tucker + MATLAB + Flat Baselines)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from scipy.io import loadmat

REPO_ROOT = Path(__file__).resolve().parents[3]
V2_DIR = Path(__file__).resolve().parent
for p in (str(REPO_ROOT), str(V2_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from srt_gmlm_icassp_exps.eeg_adhd.prepare_eeg_adhd_data import load_eeg_nested_fold  # noqa: E402
from eeg_metrics import (  # noqa: E402
    compute_epoch_and_subject_metrics,
    compute_factor_structure_metrics,
)

MATLAB_FIELDS = ("MatrixReg", "Sparse_CP_GLM", "Ridge_CP_GLM")


def collect_matlab_rows(
    data_npz: Path,
    matlab_raw_dir: Path,
    outer_k: int = 5,
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for mf in sorted(matlab_raw_dir.glob(f"eeg_cv{outer_k}_f*.mat")):
        payload = loadmat(str(mf), squeeze_me=True, struct_as_record=False)
        res = payload["results"]
        fold = int(res.fold)
        nested = load_eeg_nested_fold(data_npz, outer_k=outer_k, fold=fold, inner_k=3)

        for field in MATLAB_FIELDS:
            if not hasattr(res, field):
                continue
            mr = getattr(res, field)
            prob_tr = np.asarray(mr.train_prob, dtype=np.float64).ravel()
            prob_te = np.asarray(mr.test_prob, dtype=np.float64).ravel()

            tr_m = compute_epoch_and_subject_metrics(
                nested["y_trainval"], prob_tr, nested["subj_trainval"], prefix="train_"
            )
            te_m = compute_epoch_and_subject_metrics(
                nested["y_test"], prob_te, nested["subj_test"], prefix="test_"
            )
            U1 = np.asarray(mr.U_1, dtype=np.float64)
            U2 = np.asarray(mr.U_2, dtype=np.float64)
            B_hat = np.asarray(mr.B_hat, dtype=np.float64)
            fac_m = compute_factor_structure_metrics(U1=U1, U2=U2, B_hat=B_hat, threshold=1e-3)

            m_name = str(mr.model_name)
            best_lda = float(mr.best_lda)
            rows.append(
                {
                    "outer_k": int(outer_k),
                    "fold": int(fold),
                    "Model": m_name,
                    "n_trials": int(mr.n_trials),
                    "rank": int(mr.rank),
                    "tau": best_lda if m_name == "Ridge-CP-GLM" else 0.0,
                    "lda_1": best_lda if m_name != "Ridge-CP-GLM" else 0.0,
                    "lda_2": best_lda if m_name != "Ridge-CP-GLM" else 0.0,
                    "fused_alpha": np.nan,
                    "best_C": np.nan,
                    "best_l1_ratio": np.nan,
                    "inner_cv_val_ep_au_roc": float(mr.inner_cv_val_ep_au_roc),
                    "inner_cv_val_ep_accuracy": float(mr.inner_cv_val_ep_accuracy),
                    "time": float(mr.time),
                    **tr_m,
                    **te_m,
                    **fac_m,
                }
            )
    return pd.DataFrame(rows)


def collect_csv_dir(rows_dir: Path, outer_k: int = 5) -> pd.DataFrame:
    frames: List[pd.DataFrame] = []
    for cf in sorted(rows_dir.glob(f"*_cv{outer_k}_f*.csv")):
        try:
            df_p = pd.read_csv(cf)
            if len(df_p) > 0:
                frames.append(df_p)
        except Exception as exc:
            print(f"[Warn] Failed reading {cf.name}: {exc}")
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def collect_all(
    data_npz: Path,
    results_dir: Path,
    outer_k: int = 5,
) -> pd.DataFrame:
    df_tucker = collect_csv_dir(results_dir / "tucker_rows", outer_k=outer_k)
    df_flat = collect_csv_dir(results_dir / "flat_rows", outer_k=outer_k)
    df_matlab = collect_matlab_rows(data_npz, results_dir / "matlab_raw", outer_k=outer_k)

    if len(df_tucker) > 0:
        df_tucker.to_csv(results_dir / f"eeg_adhd_cv{outer_k}_v2_tucker.csv", index=False)
    if len(df_flat) > 0:
        df_flat.to_csv(results_dir / f"eeg_adhd_cv{outer_k}_v2_flat.csv", index=False)
    if len(df_matlab) > 0:
        df_matlab.to_csv(results_dir / f"eeg_adhd_cv{outer_k}_v2_matlab.csv", index=False)

    parts = [d for d in (df_tucker, df_matlab, df_flat) if len(d) > 0]
    if not parts:
        print(f"[Warn] No EEG-ADHD v2 results found in {results_dir}")
        return pd.DataFrame()

    combined = pd.concat(parts, ignore_index=True)
    combined = combined.drop_duplicates(subset=["outer_k", "fold", "Model"], keep="last")
    combined = combined.sort_values(["Model", "fold"]).reset_index(drop=True)
    out_path = results_dir / f"eeg_adhd_cv{outer_k}_v2_combined.csv"
    combined.to_csv(out_path, index=False)
    print(
        f"[Collected EEG-ADHD CV{outer_k}] Tucker={len(df_tucker)}, MATLAB={len(df_matlab)}, "
        f"Flat={len(df_flat)} -> Combined={len(combined)} rows saved to {out_path.name}"
    )
    return combined


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect all EEG-ADHD v2 nested CV outputs.")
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
    parser.add_argument("--outer-k", type=int, default=5)
    args = parser.parse_args()
    collect_all(Path(args.data_npz), Path(args.results_dir), outer_k=args.outer_k)


if __name__ == "__main__":
    main()
