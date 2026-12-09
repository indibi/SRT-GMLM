"""Export shared pre-processed EEG-ADHD log-PSD matrices (.npz and .mat) with fold indices.

Extracts non-overlapping 15s epochs (n_sample_per_subj=4) for all 121 subjects (61 ADHD,
60 Control) -> 484 matrices of shape (19, 893) (channels x log10-PSD frequency bins in [0.5, 60] Hz).

Saves both:
  - ``data/eeg_adhd/v2/eeg_adhd_logpsd_15s_n4.npz`` (0-based indices, X shape [484, 19, 893])
  - ``data/eeg_adhd/v2/eeg_adhd_logpsd_15s_n4.mat`` (1-based indices, X shape [19, 893, 484])

Includes precomputed, strictly subject-grouped & class-stratified splits:
  - ``proto``: single split (25% test subjects, 25% of remaining as val subjects, seed=42)
  - ``cv5_f{0..4}``: 5-fold StratifiedGroupKFold outer splits + 25% inner val split per fold
  - ``cv10_f{0..9}``: 10-fold StratifiedGroupKFold outer splits + 25% inner val split per fold

All epochs of a given subject stay strictly in the same partition (zero subject leakage).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any, Dict, Tuple

import numpy as np
from scipy.io import savemat
from sklearn.model_selection import StratifiedKFold, train_test_split

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from srt_gmlm_icassp_exps.eeg_adhd.adhd_mne import load_adhd_fif_dataset  # noqa: E402
from srt_gmlm_icassp_exps.eeg_adhd.create_epochs_and_psd import (  # noqa: E402
    create_sliding_window_epochs,
)


def _extract_all_subjects(
    fif_dir: Path,
    duration: float = 15.0,
    overlap: float = 0.0,
    n_sample_per_subj: int = 4,
    fmin: float = 0.5,
    fmax: float = 60.0,
) -> Dict[str, Any]:
    adhd_dataset = load_adhd_fif_dataset(fif_dir, preload=False, verbose=False)
    ids = list(adhd_dataset["ids"])
    ch_names = list(adhd_dataset["ch_names"])
    event_ids = dict(ADHD=1, Control=0)

    X_list = []
    y_list = []
    subj_idx_list = []
    subj_id_per_epoch = []
    subj_labels = []
    freqs_ref = None

    for s_idx, sid in enumerate(ids):
        raw = adhd_dataset["raws"][sid]
        subj_class = adhd_dataset["subject_info"][sid]["Class"]
        is_adhd = 1 if subj_class == "ADHD" else 0
        subj_labels.append(is_adhd)

        epochs = create_sliding_window_epochs(
            raw, duration=duration, overlap=overlap, event_id=event_ids, verbose=False
        )
        if len(epochs) < n_sample_per_subj:
            raise ValueError(
                f"Subject {sid} only has {len(epochs)} epochs (< {n_sample_per_subj}) "
                f"at duration={duration}s, overlap={overlap}s."
            )
        spectrum = epochs[:n_sample_per_subj].compute_psd(
            picks="eeg", fmin=fmin, fmax=fmax, verbose=False
        )
        psds, freqs = spectrum.get_data(return_freqs=True)
        if freqs_ref is None:
            freqs_ref = np.asarray(freqs, dtype=np.float64)
        log_psds = np.log10(psds).astype(np.float64)  # (n_sample_per_subj, 19, 893)

        X_list.append(log_psds)
        y_list.extend([is_adhd] * log_psds.shape[0])
        subj_idx_list.extend([s_idx] * log_psds.shape[0])
        subj_id_per_epoch.extend([sid] * log_psds.shape[0])

    X = np.concatenate(X_list, axis=0)  # (484, 19, 893)
    y = np.asarray(y_list, dtype=np.float64)
    epoch_subj_idx = np.asarray(subj_idx_list, dtype=np.int64)
    epoch_subj_ids = np.asarray(subj_id_per_epoch, dtype=str)
    subj_labels_arr = np.asarray(subj_labels, dtype=np.int64)

    return {
        "X": X,
        "y": y,
        "epoch_subj_idx": epoch_subj_idx,
        "epoch_subj_ids": epoch_subj_ids,
        "subject_ids": np.asarray(ids, dtype=str),
        "subject_labels": subj_labels_arr,
        "ch_names": np.asarray(ch_names, dtype=str),
        "freqs": freqs_ref,
        "duration": np.float64(duration),
        "overlap": np.float64(overlap),
        "n_sample_per_subj": np.int64(n_sample_per_subj),
    }


def _subj_indices_to_epoch_indices(
    subj_indices: np.ndarray, epoch_subj_idx: np.ndarray
) -> np.ndarray:
    mask = np.isin(epoch_subj_idx, subj_indices)
    return np.flatnonzero(mask).astype(np.int64)


def _build_splits(
    subject_labels: np.ndarray,
    epoch_subj_idx: np.ndarray,
    seed: int = 42,
    val_ratio: float = 0.25,
    proto_test_ratio: float = 0.25,
) -> Dict[str, np.ndarray]:
    n_subj = len(subject_labels)
    all_subj = np.arange(n_subj, dtype=np.int64)
    splits: Dict[str, np.ndarray] = {}

    # 1. Single prototype split (matching 0.03 notebook: test_ratio=0.25, val_ratio=0.25, seed=42)
    tv_s, te_s = train_test_split(
        all_subj, test_size=proto_test_ratio, stratify=subject_labels, random_state=seed
    )
    tr_s, va_s = train_test_split(
        tv_s, test_size=val_ratio, stratify=subject_labels[tv_s], random_state=seed + 1
    )
    splits["proto_train_idx"] = _subj_indices_to_epoch_indices(tr_s, epoch_subj_idx)
    splits["proto_val_idx"] = _subj_indices_to_epoch_indices(va_s, epoch_subj_idx)
    splits["proto_test_idx"] = _subj_indices_to_epoch_indices(te_s, epoch_subj_idx)

    # 2. Precomputed 5-fold and 10-fold subject-stratified outer CV splits
    #    PLUS inner 3-fold subject-stratified CV splits inside each outer train+val set!
    for K in (5, 10):
        skf = StratifiedKFold(n_splits=K, shuffle=True, random_state=seed)
        for f_idx, (tv_s, te_s) in enumerate(skf.split(all_subj, subject_labels)):
            tr_s, va_s = train_test_split(
                tv_s,
                test_size=val_ratio,
                stratify=subject_labels[tv_s],
                random_state=seed + 100 * K + f_idx,
            )
            prefix = f"cv{K}_f{f_idx}"
            splits[f"{prefix}_train_idx"] = _subj_indices_to_epoch_indices(tr_s, epoch_subj_idx)
            splits[f"{prefix}_val_idx"] = _subj_indices_to_epoch_indices(va_s, epoch_subj_idx)
            splits[f"{prefix}_trainval_idx"] = _subj_indices_to_epoch_indices(tv_s, epoch_subj_idx)
            splits[f"{prefix}_test_idx"] = _subj_indices_to_epoch_indices(te_s, epoch_subj_idx)

            # Inner 3-fold subject-stratified CV within tv_s (zero leakage from te_s)
            inner_skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed + 1000 * K + f_idx)
            for in_idx, (in_tr_pos, in_va_pos) in enumerate(
                inner_skf.split(tv_s, subject_labels[tv_s])
            ):
                in_tr_s = tv_s[in_tr_pos]
                in_va_s = tv_s[in_va_pos]
                splits[f"{prefix}_in{in_idx}_train_idx"] = _subj_indices_to_epoch_indices(
                    in_tr_s, epoch_subj_idx
                )
                splits[f"{prefix}_in{in_idx}_val_idx"] = _subj_indices_to_epoch_indices(
                    in_va_s, epoch_subj_idx
                )

    return splits


def standardize_from_train(
    X_fit: np.ndarray, *others: np.ndarray, eps: float = 1e-12
) -> Tuple[np.ndarray, ...]:
    """Fit element-wise (mu, std) strictly on X_fit (ddof=0) and transform X_fit + others."""
    mu = np.mean(X_fit, axis=0, keepdims=True)
    std = np.std(X_fit, axis=0, keepdims=True)
    std_safe = np.where(std > eps, std, 1.0)
    out = [(X_fit - mu) / std_safe]
    for arr in others:
        out.append((arr - mu) / std_safe)
    return tuple(out)


def load_eeg_split(
    npz_path: str | Path,
    split_name: str = "proto",
    standardize_mode: str = "train_only",
) -> Dict[str, Any]:
    """Load a precomputed subject-grouped EEG-ADHD split with strict train-only standardization.

    Returns both train/val/test (standardized by X_train) and trainval/test_refit
    (standardized by X_train ∪ X_val) so both no-refit and refit protocols can be evaluated.
    """
    with np.load(npz_path, allow_pickle=False) as d:
        X = np.asarray(d["X"], dtype=np.float64)
        y = np.asarray(d["y"], dtype=np.float64)
        epoch_subj_idx = np.asarray(d["epoch_subj_idx"], dtype=np.int64)
        epoch_subj_ids = np.asarray(d["epoch_subj_ids"], dtype=str)
        ch_names = np.asarray(d["ch_names"], dtype=str)
        freqs = np.asarray(d["freqs"], dtype=np.float64)

        tr_idx = np.asarray(d[f"{split_name}_train_idx"], dtype=np.int64)
        va_idx = np.asarray(d[f"{split_name}_val_idx"], dtype=np.int64)
        te_idx = np.asarray(d[f"{split_name}_test_idx"], dtype=np.int64)

    # Verify zero subject overlap across partitions
    s_tr = set(epoch_subj_idx[tr_idx].tolist())
    s_va = set(epoch_subj_idx[va_idx].tolist())
    s_te = set(epoch_subj_idx[te_idx].tolist())
    assert not (s_tr & s_va) and not (s_tr & s_te) and not (s_va & s_te), "Subject leakage detected!"

    tv_idx = np.concatenate([tr_idx, va_idx])

    X_tr_raw, X_va_raw, X_te_raw = X[tr_idx], X[va_idx], X[te_idx]
    X_tv_raw = X[tv_idx]

    if standardize_mode == "train_only":
        X_tr, X_val, X_test = standardize_from_train(X_tr_raw, X_va_raw, X_te_raw)
        X_tv, X_test_refit = standardize_from_train(X_tv_raw, X_te_raw)
    elif standardize_mode == "none":
        X_tr, X_val, X_test = X_tr_raw, X_va_raw, X_te_raw
        X_tv, X_test_refit = X_tv_raw, X_te_raw
    else:
        raise ValueError(f"Unknown standardize_mode: {standardize_mode}")

    return {
        "split_name": split_name,
        "dims": tuple(X.shape[1:]),
        "X_tr": X_tr,
        "y_tr": y[tr_idx],
        "subj_tr": epoch_subj_ids[tr_idx],
        "X_val": X_val,
        "y_val": y[va_idx],
        "subj_val": epoch_subj_ids[va_idx],
        "X_test": X_test,
        "y_test": y[te_idx],
        "subj_test": epoch_subj_ids[te_idx],
        "X_trainval": X_tv,
        "y_trainval": y[tv_idx],
        "subj_trainval": epoch_subj_ids[tv_idx],
        "X_test_refit": X_test_refit,
        "ch_names": ch_names,
        "freqs": freqs,
    }


def load_eeg_nested_fold(
    npz_path: str | Path,
    outer_k: int = 5,
    fold: int = 0,
    inner_k: int = 3,
) -> Dict[str, Any]:
    """Load an outer CV fold + its precomputed inner subject-grouped CV folds (strict train-only standardization)."""
    prefix = f"cv{outer_k}_f{fold}"
    with np.load(npz_path, allow_pickle=False) as d:
        X = np.asarray(d["X"], dtype=np.float64)
        y = np.asarray(d["y"], dtype=np.float64)
        epoch_subj_idx = np.asarray(d["epoch_subj_idx"], dtype=np.int64)
        epoch_subj_ids = np.asarray(d["epoch_subj_ids"], dtype=str)
        ch_names = np.asarray(d["ch_names"], dtype=str)
        freqs = np.asarray(d["freqs"], dtype=np.float64)

        tv_idx = np.asarray(d[f"{prefix}_trainval_idx"], dtype=np.int64)
        te_idx = np.asarray(d[f"{prefix}_test_idx"], dtype=np.int64)
        s_tv = set(epoch_subj_idx[tv_idx].tolist())
        s_te = set(epoch_subj_idx[te_idx].tolist())
        assert not (s_tv & s_te), f"Outer leakage detected in {prefix}!"

        inner_folds = []
        for in_idx in range(inner_k):
            itr = np.asarray(d[f"{prefix}_in{in_idx}_train_idx"], dtype=np.int64)
            iva = np.asarray(d[f"{prefix}_in{in_idx}_val_idx"], dtype=np.int64)
            s_itr = set(epoch_subj_idx[itr].tolist())
            s_iva = set(epoch_subj_idx[iva].tolist())
            assert not (s_itr & s_iva), f"Inner leakage detected in {prefix}_in{in_idx}!"
            assert (s_itr | s_iva) == s_tv, f"Inner fold {in_idx} does not partition outer trainval!"
            X_tr, X_val = standardize_from_train(X[itr], X[iva])
            inner_folds.append(
                {
                    "inner_fold": in_idx,
                    "X_tr": X_tr,
                    "y_tr": y[itr],
                    "subj_tr": epoch_subj_ids[itr],
                    "X_val": X_val,
                    "y_val": y[iva],
                    "subj_val": epoch_subj_ids[iva],
                }
            )

    X_tv_std, X_te_std = standardize_from_train(X[tv_idx], X[te_idx])
    return {
        "prefix": prefix,
        "outer_k": int(outer_k),
        "fold": int(fold),
        "inner_k": int(inner_k),
        "dims": tuple(X.shape[1:]),
        "inner_folds": inner_folds,
        "X_trainval": X_tv_std,
        "y_trainval": y[tv_idx],
        "subj_trainval": epoch_subj_ids[tv_idx],
        "X_test": X_te_std,
        "y_test": y[te_idx],
        "subj_test": epoch_subj_ids[te_idx],
        "ch_names": ch_names,
        "freqs": freqs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export shared EEG-ADHD log-PSD .npz and .mat archives.")
    parser.add_argument(
        "--fif-dir",
        type=str,
        default=str(REPO_ROOT / "data/eeg_adhd/raw_fif"),
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=str(REPO_ROOT / "data/eeg_adhd/v2"),
    )
    parser.add_argument("--duration", type=float, default=15.0)
    parser.add_argument("--overlap", type=float, default=0.0)
    parser.add_argument("--n-sample-per-subj", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"eeg_adhd_logpsd_{int(args.duration)}s_n{args.n_sample_per_subj}"

    print(f"Extracting EEG log-PSD from {args.fif_dir}...", flush=True)
    data = _extract_all_subjects(
        fif_dir=Path(args.fif_dir),
        duration=args.duration,
        overlap=args.overlap,
        n_sample_per_subj=args.n_sample_per_subj,
    )
    splits = _build_splits(
        subject_labels=data["subject_labels"],
        epoch_subj_idx=data["epoch_subj_idx"],
        seed=args.seed,
    )

    npz_payload = {**data, **splits}
    npz_path = out_dir / f"{stem}.npz"
    np.savez_compressed(npz_path, **npz_payload)
    print(f"[Saved NPZ] {npz_path} ({npz_path.stat().st_size / 1024 / 1024:.2f} MB)")

    # MATLAB payload: sample axis LAST -> X shape (19, 893, 484), 1-based indices
    mat_payload: Dict[str, Any] = {
        "X": np.transpose(data["X"], (1, 2, 0)).copy(),
        "y": data["y"].reshape(-1, 1),
        "epoch_subj_idx": (data["epoch_subj_idx"] + 1).reshape(-1, 1),
        "subject_labels": data["subject_labels"].reshape(-1, 1),
        "freqs": data["freqs"].reshape(-1, 1),
        "duration": data["duration"],
        "overlap": data["overlap"],
        "n_sample_per_subj": data["n_sample_per_subj"],
    }
    for k, v in splits.items():
        mat_payload[k] = (v + 1).reshape(-1, 1)

    mat_path = out_dir / f"{stem}.mat"
    savemat(str(mat_path), mat_payload, do_compression=True)
    print(f"[Saved MAT] {mat_path} ({mat_path.stat().st_size / 1024 / 1024:.2f} MB)")

    # Print split summary
    X = data["X"]
    print(
        f"Dataset summary: X={X.shape}, ADHD epochs={int(data['y'].sum())}, "
        f"Control epochs={int((1 - data['y']).sum())}"
    )
    print(
        f"Proto split (epochs): train={len(splits['proto_train_idx'])}, "
        f"val={len(splits['proto_val_idx'])}, test={len(splits['proto_test_idx'])}"
    )
    print(
        f"CV5 fold 0 (epochs):  train={len(splits['cv5_f0_train_idx'])}, "
        f"val={len(splits['cv5_f0_val_idx'])}, test={len(splits['cv5_f0_test_idx'])}"
    )


if __name__ == "__main__":
    main()
