"""Standalone Optuna hyper-parameter search & evaluation script for SRT-GMLM.

Inherits optimal factor ranks (r_1, r_2, r_3) from the corresponding RT-GMLM Optuna study
(or accepts explicit ``--ranks r1,r2,r3``), and searches core ridge ``tau`` plus mode-1
and mode-2 sparsity penalties ``(lda_1, lda_2)`` with ``lda_3 = 0.0`` strictly fixed.
Evaluates unified classification, recovery, and rotation-invariant mode-wise factor row
support recovery metrics via ``metrics.py``.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from time import perf_counter
from typing import Dict, Optional, Sequence

import numpy as np
import optuna
import torch

SYNTH_DIR = Path(__file__).resolve().parents[1]
if str(SYNTH_DIR) not in sys.path:
    sys.path.insert(0, str(SYNTH_DIR))

from generate_data import load_eg1_split  # noqa: E402
from python_models.optuna_common import (  # noqa: E402
    append_result_row,
    create_optuna_study,
    fit_and_eval_candidate,
    load_best_ranks_from_rt_study,
    log_optuna_trial_wandb,
)


def run_srt_gmlm_optuna(
    data_dir: str,
    cardinality: int,
    seed: int,
    n_train: int,
    ranks: Optional[Sequence[int]] = None,
    n_trials: int = 30,
    tau_min: float = 1e-6,
    tau_max: float = 1.0,
    lda_min: float = 1e-4,
    lda_max: float = 0.2,
    selection_metric: str = "val_au_roc",
    support_threshold: float = 1e-3,
    preset: str = "relaxed",
    retraction: str = "qr",
    max_it: int | None = None,
    device: str = "cuda:0",
    storage_dir: str | Path = SYNTH_DIR / "results/v2/optuna_studies",
    results_csv: str | Path | None = None,
    wandb_project: str | None = None,
    overwrite: bool = False,
) -> Dict:
    split_data = load_eg1_split(data_dir=data_dir, cardinality=cardinality, seed=seed, n_train=n_train)

    if ranks is None:
        fixed_ranks = load_best_ranks_from_rt_study(
            storage_dir=storage_dir,
            cardinality=cardinality,
            seed=seed,
            n_train=n_train,
        )
        ranks_source = "RT-GMLM_study"
    else:
        fixed_ranks = tuple(int(r) for r in ranks)
        ranks_source = "cli_override"

    study_name = f"SRT-GMLM_c{cardinality}_s{seed}_n{n_train}"
    study = create_optuna_study(
        study_name=study_name,
        storage_dir=storage_dir,
        selection_metric=selection_metric,
        seed=seed,
        overwrite=overwrite,
    )
    study.set_user_attr("fixed_ranks", list(fixed_ranks))
    study.set_user_attr("ranks_source", ranks_source)

    bcd_overrides = {"max_it": int(max_it)} if max_it is not None else None

    def objective(trial: optuna.Trial) -> float:
        tau = trial.suggest_float("tau", tau_min, tau_max, log=True)
        lda_1 = trial.suggest_float("lda_1", lda_min, lda_max, log=True)
        lda_2 = trial.suggest_float("lda_2", lda_min, lda_max, log=True)
        ldas = [float(lda_1), float(lda_2), 0.0]  # Mode 3 strictly dense (lda_3 = 0.0)

        try:
            _, metrics, elapsed = fit_and_eval_candidate(
                split_data=split_data,
                ranks=fixed_ranks,
                tau=tau,
                ldas=ldas,
                device=device,
                seed=seed,
                preset=preset,
                retraction=retraction,
                support_threshold=support_threshold,
                bcd_overrides=bcd_overrides,
            )
        except Exception as exc:
            trial.set_user_attr("error", str(exc))
            return float("inf") if selection_metric.endswith("loss") else float("-inf")
        for k, v in metrics.items():
            if isinstance(v, (int, float, np.floating, np.integer)):
                trial.set_user_attr(k, float(v))
        trial.set_user_attr("fit_time", float(elapsed))

        log_optuna_trial_wandb(
            wandb_project=wandb_project,
            group=f"eg1_c{cardinality}_v2",
            run_name=f"{study_name}-t{trial.number}",
            tags=["SRT-GMLM", "optuna", "trial_run", preset],
            config={
                "model": "SRT-GMLM",
                "cardinality": cardinality,
                "seed": seed,
                "n_train": n_train,
                "ranks": list(fixed_ranks),
                "ranks_source": ranks_source,
                "tau": float(tau),
                "ldas": ldas,
                "preset": preset,
            },
            metrics={**metrics, "fit_time": elapsed},
        )
        return float(metrics[selection_metric])

    t0 = perf_counter()
    remaining = max(0, n_trials - len(study.trials))
    if remaining > 0:
        study.optimize(objective, n_trials=remaining)
    total_time = perf_counter() - t0

    bt = study.best_trial
    best_tau = float(bt.params["tau"])
    best_lda_1 = float(bt.params["lda_1"])
    best_lda_2 = float(bt.params["lda_2"])
    study.trials_dataframe().to_csv(Path(storage_dir) / f"{study_name}_trials.csv", index=False)

    row = {
        "seed": int(seed),
        "n_train": int(n_train),
        "cardinality": int(cardinality),
        "Model": "SRT-GMLM",
        "selection_metric": selection_metric,
        "support_threshold": float(support_threshold),
        "solver_preset": preset,
        "rank_1": fixed_ranks[0],
        "rank_2": fixed_ranks[1],
        "rank_3": fixed_ranks[2],
        "cp_rank": np.nan,
        "tau": best_tau,
        "lda_1": best_lda_1,
        "lda_2": best_lda_2,
        "lda_3": 0.0,
        "best_C": np.nan,
        "n_trials": len(study.trials),
        "time": float(total_time),
        **{k: v for k, v in bt.user_attrs.items()},
    }
    if results_csv is not None:
        append_result_row(row, Path(results_csv))
    print(
        f"[SRT-GMLM] c={cardinality} s={seed} n={n_train} | ranks={fixed_ranks} ({ranks_source}), "
        f"tau={best_tau:.3g}, ldas=({best_lda_1:.3g}, {best_lda_2:.3g}, 0) | "
        f"{selection_metric}={bt.value:.4f} | test_au_roc={row.get('test_au_roc', np.nan):.4f} | "
        f"supp_f1={row.get('mean_sparse_supp_f1', np.nan):.4f} | total={total_time:.1f}s"
    )
    return row


def main():
    parser = argparse.ArgumentParser(description="Optuna hyperparameter search for SRT-GMLM.")
    parser.add_argument("--data-dir", type=str, default="data/synthetic/eg1")
    parser.add_argument("--cardinality", type=int, required=True, choices=[4, 8, 16])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--n-train", type=int, required=True)
    parser.add_argument(
        "--ranks",
        type=str,
        default=None,
        help='Optional comma-separated ranks "r1,r2,r3". If omitted, inherits best ranks from RT-GMLM study.',
    )
    parser.add_argument("--n-trials", type=int, default=30)
    parser.add_argument("--tau-min", type=float, default=1e-6)
    parser.add_argument("--tau-max", type=float, default=1.0)
    parser.add_argument("--lda-min", type=float, default=1e-4)
    parser.add_argument("--lda-max", type=float, default=0.2)
    parser.add_argument("--selection-metric", type=str, default="val_au_roc")
    parser.add_argument("--support-threshold", type=float, default=1e-3)
    parser.add_argument("--preset", type=str, default="relaxed", choices=["strict", "relaxed"])
    parser.add_argument("--retraction", type=str, default="qr", choices=["qr", "polar"])
    parser.add_argument("--max-it", type=int, default=None)
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--storage-dir", type=str, default=str(SYNTH_DIR / "results/v2/optuna_studies"))
    parser.add_argument("--results-csv", type=str, default=None)
    parser.add_argument("--wandb-project", type=str, default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    ranks_override = [int(r.strip()) for r in args.ranks.split(",")] if args.ranks else None
    out_csv = args.results_csv or str(
        SYNTH_DIR / f"results/v2/eg1-spltr_logreg_c{args.cardinality}_v2_srt_gmlm.csv"
    )
    run_srt_gmlm_optuna(
        data_dir=args.data_dir,
        cardinality=args.cardinality,
        seed=args.seed,
        n_train=args.n_train,
        ranks=ranks_override,
        n_trials=args.n_trials,
        tau_min=args.tau_min,
        tau_max=args.tau_max,
        lda_min=args.lda_min,
        lda_max=args.lda_max,
        selection_metric=args.selection_metric,
        support_threshold=args.support_threshold,
        preset=args.preset,
        retraction=args.retraction,
        max_it=args.max_it,
        device=args.device,
        storage_dir=args.storage_dir,
        results_csv=out_csv,
        wandb_project=args.wandb_project,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
