"""Standalone CLI runner for pure sklearn LogisticRegression(solver='saga') + Optuna on eg1 v2.

Reads pre-generated splits from ``data/synthetic/eg1/``, tunes ``(C, l1_ratio)`` jointly via
Optuna TPE selecting by ``val_au_roc`` (matching the Tucker-GMLM and MATLAB TensorReg protocols),
and writes one atomic CSV per ``(cardinality, seed, n_train)`` under
``results/v2/elasticnet_rows/`` (race-free under SLURM job arrays).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

SYNTH_DIR = Path(__file__).resolve().parents[1]
if str(SYNTH_DIR) not in sys.path:
    sys.path.insert(0, str(SYNTH_DIR))

from generate_data import load_eg1_split  # noqa: E402
from python_models.vectorized_benchmarks import run_vectorized_benchmark_v2  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run pure sklearn ElasticNet LogisticRegression + Optuna on eg1 v2 splits."
    )
    parser.add_argument("--data-dir", type=str, default="data/synthetic/eg1")
    parser.add_argument("--cardinality", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--n-train-list", type=str, default="400,800,1600,3200")
    parser.add_argument("--n-trials", type=int, default=30)
    parser.add_argument("--c-min", type=float, default=1e-4)
    parser.add_argument("--c-max", type=float, default=1e2)
    parser.add_argument("--selection-metric", type=str, default="val_au_roc")
    parser.add_argument("--support-threshold", type=float, default=1e-3)
    parser.add_argument("--max-iter", type=int, default=250)
    parser.add_argument("--tol", type=float, default=1e-3)
    parser.add_argument("--refit-max-iter", type=int, default=500)
    parser.add_argument("--refit-tol", type=float, default=1e-4)
    parser.add_argument("--n-jobs", type=int, default=10)
    parser.add_argument(
        "--rows-dir",
        type=str,
        default=str(SYNTH_DIR / "results/v2/elasticnet_rows"),
    )
    parser.add_argument(
        "--studies-dir",
        type=str,
        default=str(SYNTH_DIR / "results/v2/optuna_studies"),
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    n_trains = [int(x.strip()) for x in args.n_train_list.split(",") if x.strip()]
    rows_dir = Path(args.rows_dir)
    rows_dir.mkdir(parents=True, exist_ok=True)

    bench_cfg = {
        "n_trials": args.n_trials,
        "c_min": args.c_min,
        "c_max": args.c_max,
        "l1_min": 0.0,
        "l1_max": 1.0,
        "max_iter": args.max_iter,
        "tol": args.tol,
        "refit_max_iter": args.refit_max_iter,
        "refit_tol": args.refit_tol,
        "fit_intercept": False,
        "n_jobs": args.n_jobs,
        "studies_dir": args.studies_dir,
        "overwrite_study": args.overwrite,
    }

    for n_tr in n_trains:
        out_csv = rows_dir / f"Vectorized-ElasticNet_c{args.cardinality}_s{args.seed}_n{n_tr}.csv"
        if out_csv.is_file() and not args.overwrite:
            print(
                f"[Skip] c={args.cardinality} s={args.seed} n={n_tr} already exists: {out_csv.name}",
                flush=True,
            )
            continue

        split = load_eg1_split(
            data_dir=args.data_dir,
            cardinality=args.cardinality,
            seed=args.seed,
            n_train=n_tr,
        )
        control_vars = {
            "seed": int(args.seed),
            "n_train": int(n_tr),
            "cardinality": int(args.cardinality),
        }
        df = run_vectorized_benchmark_v2(
            model_name="vectorized_elasticnet",
            split_data=split,
            control_vars=control_vars,
            benchmark_cfg=bench_cfg,
            selection_metric=args.selection_metric,
            support_threshold=args.support_threshold,
        )

        tmp_csv = out_csv.with_suffix(".csv.tmp")
        df.to_csv(tmp_csv, index=False)
        tmp_csv.replace(out_csv)

        r = df.iloc[0]
        print(
            f"[Vectorized-ElasticNet] c={args.cardinality} s={args.seed} n={n_tr} | "
            f"best_C={r['best_C']:.4g}, best_l1_ratio={r['best_l1_ratio']:.2f} | "
            f"val_au_roc={r['val_au_roc']:.4f} | test_score={r['test_score']:.4f} | "
            f"test_au_roc={r['test_au_roc']:.4f} | time={r['time']:.1f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
