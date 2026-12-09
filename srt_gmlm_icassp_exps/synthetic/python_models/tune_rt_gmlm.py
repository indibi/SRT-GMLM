"""Standalone Optuna hyper-parameter search & evaluation script for RT-GMLM (Ridge Tucker).

Searches independent per-mode Tucker ranks (r_1, r_2, r_3) in [rank_min, rank_max]^3
and core ridge penalty tau in [tau_min, tau_max] (log-uniform), with ldas = [0, 0, 0],
using the improved TuckerRegressorBCD solver on pre-generated data/synthetic/eg1/.
Persists ``best_ranks`` and ``best_tau`` in the SQLite Optuna study for downstream
SRT-GMLM tuning (``tune_srt_gmlm.py``).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from time import perf_counter
from typing import Dict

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
    log_optuna_trial_wandb,
)


def run_rt_gmlm_optuna(
    data_dir: str,
    cardinality: int,
    seed: int,
    n_train: int,
    n_trials: int = 30,
    rank_min: int = 1,
    rank_max: int = 5,
    tau_min: float = 1e-6,
    tau_max: float = 1.0,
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
    study_name = f"RT-GMLM_c{cardinality}_s{seed}_n{n_train}"
    study = create_optuna_study(
        study_name=study_name,
        storage_dir=storage_dir,
        selection_metric=selection_metric,
        seed=seed,
        overwrite=overwrite,
    )

    bcd_overrides = {"max_it": int(max_it)} if max_it is not None else None
    zero_ldas = [0.0, 0.0, 0.0]

    def objective(trial: optuna.Trial) -> float:
        ranks = (
            trial.suggest_int("rank_1", rank_min, rank_max),
            trial.suggest_int("rank_2", rank_min, rank_max),
            trial.suggest_int("rank_3", rank_min, rank_max),
        )
        tau = trial.suggest_float("tau", tau_min, tau_max, log=True)

        try:
            _, metrics, elapsed = fit_and_eval_candidate(
                split_data=split_data,
                ranks=ranks,
                tau=tau,
                ldas=zero_ldas,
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
            tags=["RT-GMLM", "optuna", "trial_run", preset],
            config={
                "model": "RT-GMLM",
                "cardinality": cardinality,
                "seed": seed,
                "n_train": n_train,
                "ranks": list(ranks),
                "tau": float(tau),
                "ldas": zero_ldas,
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
    best_ranks = (int(bt.params["rank_1"]), int(bt.params["rank_2"]), int(bt.params["rank_3"]))
    best_tau = float(bt.params["tau"])
    study.set_user_attr("best_ranks", list(best_ranks))
    study.set_user_attr("best_tau", best_tau)
    study.trials_dataframe().to_csv(Path(storage_dir) / f"{study_name}_trials.csv", index=False)

    row = {
        "seed": int(seed),
        "n_train": int(n_train),
        "cardinality": int(cardinality),
        "Model": "RT-GMLM",
        "selection_metric": selection_metric,
        "support_threshold": float(support_threshold),
        "solver_preset": preset,
        "rank_1": best_ranks[0],
        "rank_2": best_ranks[1],
        "rank_3": best_ranks[2],
        "cp_rank": np.nan,
        "tau": best_tau,
        "lda_1": 0.0,
        "lda_2": 0.0,
        "lda_3": 0.0,
        "best_C": np.nan,
        "n_trials": len(study.trials),
        "time": float(total_time),
        **{k: v for k, v in bt.user_attrs.items()},
    }
    if results_csv is not None:
        append_result_row(row, Path(results_csv))
    print(
        f"[RT-GMLM] c={cardinality} s={seed} n={n_train} | best ranks={best_ranks}, tau={best_tau:.3g} | "
        f"{selection_metric}={bt.value:.4f} | test_au_roc={row.get('test_au_roc', np.nan):.4f} "
        f"| total={total_time:.1f}s"
    )
    return row


def main():
    parser = argparse.ArgumentParser(description="Optuna hyperparameter search for RT-GMLM.")
    parser.add_argument("--data-dir", type=str, default="data/synthetic/eg1")
    parser.add_argument("--cardinality", type=int, required=True, choices=[4, 8, 16])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--n-train", type=int, required=True)
    parser.add_argument("--n-trials", type=int, default=30)
    parser.add_argument("--rank-min", type=int, default=1)
    parser.add_argument("--rank-max", type=int, default=5)
    parser.add_argument("--tau-min", type=float, default=1e-6)
    parser.add_argument("--tau-max", type=float, default=1.0)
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

    out_csv = args.results_csv or str(
        SYNTH_DIR / f"results/v2/eg1-spltr_logreg_c{args.cardinality}_v2_rt_gmlm.csv"
    )
    run_rt_gmlm_optuna(
        data_dir=args.data_dir,
        cardinality=args.cardinality,
        seed=args.seed,
        n_train=args.n_train,
        n_trials=args.n_trials,
        rank_min=args.rank_min,
        rank_max=args.rank_max,
        tau_min=args.tau_min,
        tau_max=args.tau_max,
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
