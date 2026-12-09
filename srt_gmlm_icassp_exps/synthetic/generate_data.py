"""Decoupled synthetic dataset generator for Experiment 1 (eg1).

Generates synthetic sparse low-Tucker-rank logistic regression realizations and saves
them in a deduplicated layout under ``data/synthetic/eg1/`` in both ``.npz`` (Python)
and ``.mat`` (MATLAB) formats so all Python and MATLAB models train, tune, and evaluate
on the exact same realizations and train/val splits:

  data/synthetic/eg1/
    predictors/
      X_seed{s}.npz          # X_train_pool (max_n_train, d1, d2, d3), X_test (n_test, d1, d2, d3)
      X_seed{s}.mat          # Same arrays transposed to (d1, d2, d3, n) for MATLAB TensorReg
    tasks/
      eg1_c{c}_seed{s}.npz   # y_train_pool, y_test, B_gt, C_gt, U_{1..3}_gt, 0-based split indices
      eg1_c{c}_seed{s}.mat   # Identical payload with 1-based split indices & column vectors y

Predictors ``X`` depend only on ``seed`` (not ``cardinality``), avoiding 3x duplication
across cardinalities while preserving exact numerical parity with ``hp_study_utils.get_data``.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, Sequence

import numpy as np
from omegaconf import OmegaConf
from scipy.io import savemat

from t_regs.synthetic_data.generate_lr_data import (
    generate_low_rank_data,
    generate_sparse_low_tucker_rank_tensor,
)
from t_regs.synthetic_data.regression import (
    generate_tensor_regression_predictors,
    generate_tensor_regression_response,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def resolve_data_dir(output_dir: str | Path) -> Path:
    path = Path(output_dir)
    if not path.is_absolute():
        path = REPO_ROOT / path
    return path


def compute_splits(
    n_train_list: Sequence[int],
    val_ratio: float,
    seed: int,
) -> Dict[int, tuple[np.ndarray, np.ndarray]]:
    """Compute exact 0-based (train_idx, val_idx) matching TuckerBCDRegularizerSearch."""
    splits: Dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for n_train in n_train_list:
        rng = np.random.default_rng(int(seed))
        perm = rng.permutation(int(n_train))
        n_val = max(1, int(int(n_train) * float(val_ratio)))
        val_idx = perm[:n_val].astype(np.int64)
        train_idx = perm[n_val:].astype(np.int64)
        splits[int(n_train)] = (train_idx, val_idx)
    return splits


def generate_eg1_datasets(
    cfg: Any,
    seeds_override: Sequence[int] | None = None,
    cardinalities_override: Sequence[int] | None = None,
    overwrite: bool = False,
    skip_mat: bool = False,
) -> Path:
    """Generate and persist all requested eg1 predictors and tasks."""
    out_dir = resolve_data_dir(cfg.output_dir)
    pred_dir = out_dir / "predictors"
    task_dir = out_dir / "tasks"
    pred_dir.mkdir(parents=True, exist_ok=True)
    task_dir.mkdir(parents=True, exist_ok=True)

    seeds = [int(s) for s in (seeds_override if seeds_override is not None else cfg.seeds)]
    cardinalities = [
        int(c) for c in (cardinalities_override if cardinalities_override is not None else cfg.cardinalities)
    ]
    n_train_list = sorted(int(n) for n in cfg.n_train_list)
    max_n_train = max(n_train_list)
    val_ratio = float(cfg.val_ratio)

    dcfg = cfg.data
    dims = tuple(int(d) for d in dcfg.dims)
    ranks = tuple(int(r) for r in dcfg.ranks)
    mode3_card = int(dcfg.get("mode3_cardinality", dims[-1]))
    expanded = bool(dcfg.expanded)
    n_samples = int(dcfg.n_samples)
    n_test = int(dcfg.n_test)
    n_train_total = n_samples - n_test
    regression_type = str(dcfg.regression_type)
    tensor_type = str(dcfg.tensor_type)

    if max_n_train > n_train_total:
        raise ValueError(
            f"max(n_train_list)={max_n_train} exceeds n_samples - n_test = {n_train_total}."
        )

    for seed in seeds:
        pred_npz = pred_dir / f"X_seed{seed}.npz"
        pred_mat = pred_dir / f"X_seed{seed}.mat"

        # Check whether any task or predictor file for this seed needs to be written
        need_pred = overwrite or (not pred_npz.exists()) or (not skip_mat and not pred_mat.exists())
        need_any_task = any(
            overwrite
            or (not (task_dir / f"eg1_c{c}_seed{seed}.npz").exists())
            or (not skip_mat and not (task_dir / f"eg1_c{c}_seed{seed}.mat").exists())
            for c in cardinalities
        )

        if not need_pred and not need_any_task:
            print(f"[Skip] seed={seed}: all predictor and task files already exist.")
            continue

        print(f"[Generate] seed={seed}: generating full X ({n_samples} x {dims})...")
        X_full = np.asarray(
            generate_tensor_regression_predictors(
                dims=dims,
                n_samples=n_samples,
                seed=seed,
            ),
            dtype=np.float64,
        )
        X_train_pool = np.ascontiguousarray(X_full[:max_n_train], dtype=np.float64)
        X_test = np.ascontiguousarray(X_full[n_train_total:], dtype=np.float64)

        if need_pred:
            if overwrite or not pred_npz.exists():
                np.savez(
                    pred_npz,
                    X_train_pool=X_train_pool,
                    X_test=X_test,
                    seed=np.int64(seed),
                    dims=np.asarray(dims, dtype=np.int64),
                    n_samples_full=np.int64(n_samples),
                )
                print(f"  -> Wrote {pred_npz.relative_to(REPO_ROOT)}")
            if not skip_mat and (overwrite or not pred_mat.exists()):
                # MATLAB TensorReg expects sample dimension LAST: [p1, p2, p3, n]
                X_tr_mat = np.asfortranarray(np.moveaxis(X_train_pool, 0, -1))
                X_te_mat = np.asfortranarray(np.moveaxis(X_test, 0, -1))
                savemat(
                    str(pred_mat),
                    {
                        "X_train_pool": X_tr_mat,
                        "X_test": X_te_mat,
                        "seed": np.int64(seed),
                        "dims": np.asarray(dims, dtype=np.int64),
                        "n_samples_full": np.int64(n_samples),
                    },
                    do_compression=False,
                )
                print(f"  -> Wrote {pred_mat.relative_to(REPO_ROOT)}")

        splits = compute_splits(n_train_list=n_train_list, val_ratio=val_ratio, seed=seed)

        for card in cardinalities:
            task_npz = task_dir / f"eg1_c{card}_seed{seed}.npz"
            task_mat = task_dir / f"eg1_c{card}_seed{seed}.mat"
            need_npz = overwrite or not task_npz.exists()
            need_mat = (not skip_mat) and (overwrite or not task_mat.exists())
            if not need_npz and not need_mat:
                print(f"  [Skip] c={card}, seed={seed}: task files already exist.")
                continue

            cardinalities_vec = (card, card, mode3_card)
            if tensor_type == "sparse_low_tucker_rank":
                B_gt, C_gt, Us_gt = generate_sparse_low_tucker_rank_tensor(
                    dims=dims,
                    ranks=ranks,
                    cardinalities=cardinalities_vec,
                    expanded=expanded,
                    seed=seed,
                    return_factors=True,
                )
            elif tensor_type == "low_tucker_rank":
                B_gt, C_gt, Us_gt = generate_low_rank_data(
                    dim=dims,
                    ranks=ranks,
                    seed=seed,
                    return_factors=True,
                )
            else:
                raise ValueError(f"Unsupported tensor_type: {tensor_type}")

            B_gt = np.asarray(B_gt, dtype=np.float64)
            C_gt = np.asarray(C_gt, dtype=np.float64)
            Us_gt = [np.asarray(u, dtype=np.float64) for u in Us_gt]

            y_full, _ = generate_tensor_regression_response(
                X=X_full,
                B=B_gt,
                noise_type=None,
                regression_type=regression_type,
                seed=seed,
            )
            y_full = np.asarray(y_full, dtype=np.float64).ravel()
            y_train_pool = np.ascontiguousarray(y_full[:max_n_train], dtype=np.float64)
            y_test = np.ascontiguousarray(y_full[n_train_total:], dtype=np.float64)

            npz_payload: Dict[str, Any] = {
                "y_train_pool": y_train_pool,
                "y_test": y_test,
                "B_gt": B_gt,
                "C_gt": C_gt,
                "seed": np.int64(seed),
                "cardinality": np.int64(card),
                "dims": np.asarray(dims, dtype=np.int64),
                "ranks": np.asarray(ranks, dtype=np.int64),
                "cardinalities": np.asarray(cardinalities_vec, dtype=np.int64),
                "n_train_list": np.asarray(n_train_list, dtype=np.int64),
                "val_ratio": np.float64(val_ratio),
                "expanded": np.bool_(expanded),
            }
            mat_payload: Dict[str, Any] = {
                "y_train_pool": y_train_pool.reshape(-1, 1),
                "y_test": y_test.reshape(-1, 1),
                "B_gt": np.asfortranarray(B_gt),
                "C_gt": np.asfortranarray(C_gt),
                "seed": np.int64(seed),
                "cardinality": np.int64(card),
                "dims": np.asarray(dims, dtype=np.int64),
                "ranks": np.asarray(ranks, dtype=np.int64),
                "cardinalities": np.asarray(cardinalities_vec, dtype=np.int64),
                "n_train_list": np.asarray(n_train_list, dtype=np.int64),
                "val_ratio": np.float64(val_ratio),
                "expanded": np.int64(1 if expanded else 0),
            }

            for m, u in enumerate(Us_gt, start=1):
                npz_payload[f"U_{m}_gt"] = u
                mat_payload[f"U_{m}_gt"] = np.asfortranarray(u)

            for n_tr, (tr_idx, va_idx) in splits.items():
                npz_payload[f"train_idx_n{n_tr}"] = tr_idx
                npz_payload[f"val_idx_n{n_tr}"] = va_idx
                # 1-based column vectors for MATLAB indexing
                mat_payload[f"train_idx_n{n_tr}"] = (tr_idx + 1).reshape(-1, 1).astype(np.int64)
                mat_payload[f"val_idx_n{n_tr}"] = (va_idx + 1).reshape(-1, 1).astype(np.int64)

            if need_npz:
                np.savez(task_npz, **npz_payload)
                print(f"  -> Wrote {task_npz.relative_to(REPO_ROOT)}")
            if need_mat:
                savemat(str(task_mat), mat_payload, do_compression=False)
                print(f"  -> Wrote {task_mat.relative_to(REPO_ROOT)}")

        del X_full, X_train_pool, X_test

    return out_dir


def load_eg1_split(
    data_dir: str | Path,
    cardinality: int,
    seed: int,
    n_train: int,
) -> Dict[str, Any]:
    """Load pre-generated .npz predictors, task labels/GT, and exact split indices."""
    base = resolve_data_dir(data_dir)
    pred_path = base / "predictors" / f"X_seed{seed}.npz"
    task_path = base / "tasks" / f"eg1_c{cardinality}_seed{seed}.npz"

    if not pred_path.is_file():
        raise FileNotFoundError(f"Missing predictor file: {pred_path}. Run generate_data.py first.")
    if not task_path.is_file():
        raise FileNotFoundError(f"Missing task file: {task_path}. Run generate_data.py first.")

    with np.load(pred_path) as pred_npz:
        X_train_all = np.asarray(pred_npz["X_train_pool"][:n_train], dtype=np.float64)
        X_test = np.asarray(pred_npz["X_test"], dtype=np.float64)

    with np.load(task_path) as task_npz:
        y_train_all = np.asarray(task_npz["y_train_pool"][:n_train], dtype=np.float64)
        y_test = np.asarray(task_npz["y_test"], dtype=np.float64)
        B_gt = np.asarray(task_npz["B_gt"], dtype=np.float64)
        C_gt = np.asarray(task_npz["C_gt"], dtype=np.float64)
        dims = tuple(int(d) for d in task_npz["dims"])
        ranks = tuple(int(r) for r in task_npz["ranks"])
        cardinalities = tuple(int(c) for c in task_npz["cardinalities"])
        Us_gt = [np.asarray(task_npz[f"U_{m}_gt"], dtype=np.float64) for m in range(1, len(dims) + 1)]

        tr_key = f"train_idx_n{n_train}"
        va_key = f"val_idx_n{n_train}"
        if tr_key in task_npz and va_key in task_npz:
            train_idx = np.asarray(task_npz[tr_key], dtype=np.int64)
            val_idx = np.asarray(task_npz[va_key], dtype=np.int64)
        else:
            val_ratio = float(task_npz["val_ratio"])
            train_idx, val_idx = compute_splits([n_train], val_ratio, seed)[n_train]

    return {
        "X_train_all": X_train_all,
        "y_train_all": y_train_all,
        "X_tr": X_train_all[train_idx],
        "y_tr": y_train_all[train_idx],
        "X_val": X_train_all[val_idx],
        "y_val": y_train_all[val_idx],
        "X_test": X_test,
        "y_test": y_test,
        "train_idx": train_idx,
        "val_idx": val_idx,
        "B_gt": B_gt,
        "C_gt": C_gt,
        "Us_gt": Us_gt,
        "dims": dims,
        "ranks": ranks,
        "cardinalities": cardinalities,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Generate shared .npz and .mat realizations for synthetic Experiment 1 (eg1)."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="eg1_data.yaml",
        help="YAML filename under synthetic/configs/ or absolute path.",
    )
    parser.add_argument(
        "--seeds",
        type=str,
        default=None,
        help='Optional comma-separated seed override, e.g. "1,10,20".',
    )
    parser.add_argument(
        "--cardinalities",
        type=str,
        default=None,
        help='Optional comma-separated cardinality override, e.g. "4,8,16".',
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing .npz and .mat files.",
    )
    parser.add_argument(
        "--skip-mat",
        action="store_true",
        help="Skip writing .mat files (only write .npz).",
    )
    args, unknown_args = parser.parse_known_args()

    cfg_path = Path(args.config)
    if not cfg_path.is_file():
        cfg_path = Path(__file__).resolve().parent / "configs" / args.config
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Data config not found: {cfg_path}")

    cfg = OmegaConf.load(cfg_path)
    if unknown_args:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(unknown_args))

    seeds_override = [int(s.strip()) for s in args.seeds.split(",")] if args.seeds else None
    cards_override = (
        [int(c.strip()) for c in args.cardinalities.split(",")] if args.cardinalities else None
    )

    out_dir = generate_eg1_datasets(
        cfg=cfg,
        seeds_override=seeds_override,
        cardinalities_override=cards_override,
        overwrite=args.overwrite,
        skip_mat=args.skip_mat,
    )
    print(f"\nData generation complete: {out_dir}")


if __name__ == "__main__":
    main()
