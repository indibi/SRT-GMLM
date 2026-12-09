"""Orchestrator for v2 Python synthetic experiments (SRT-GMLM + Vectorized GLM baselines).

Reads pre-generated realizations & exact train/val splits from ``data/synthetic/eg1/``
(created by ``generate_data.py``), skips already-completed ``(seed, n_train, model)``
entries in the output CSV for safe SLURM resumption, and dispatches work across GPUs
using Dask distributed (with sequential fallback).
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from itertools import product
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from dotenv import load_dotenv
from omegaconf import OmegaConf
import pandas as pd
import torch
import wandb

from generate_data import load_eg1_split
from python_models.tucker_runner import expected_tucker_model_names, run_tucker_v2
from python_models.vectorized_benchmarks import (
    MODEL_DISPLAY_NAMES,
    run_vectorized_benchmark_v2,
)


def append_df_to_csv(df: pd.DataFrame, file_path: Path) -> None:
    """Safely append rows to CSV preserving strict column alignment."""
    if df is None or len(df) == 0:
        return
    file_path.parent.mkdir(parents=True, exist_ok=True)
    if not file_path.exists() or os.stat(file_path).st_size == 0:
        df.to_csv(file_path, mode="w", index=False)
        return

    existing_header = pd.read_csv(file_path, nrows=0).columns.tolist()
    combined_cols = list(existing_header)
    for col in df.columns:
        if col not in combined_cols:
            combined_cols.append(col)

    if combined_cols != existing_header:
        existing_df = pd.read_csv(file_path)
        merged = pd.concat([existing_df, df], ignore_index=True)
        merged.to_csv(file_path, index=False)
    else:
        aligned = df.reindex(columns=existing_header)
        aligned.to_csv(file_path, mode="a", index=False, header=False)


def load_completed_keys(file_path: Path) -> Set[Tuple[int, int, str]]:
    """Return set of (seed, n_train, Model) already saved in results CSV."""
    if not file_path.exists() or os.stat(file_path).st_size == 0:
        return set()
    df = pd.read_csv(file_path, usecols=["seed", "n_train", "Model"])
    return {
        (int(row.seed), int(row.n_train), str(row.Model))
        for row in df.itertuples(index=False)
    }


def expected_models_for_key(model_key: str, model_cfg: Dict[str, Any]) -> List[str]:
    m_name = str(model_cfg.get("model_name", model_key))
    if m_name in ("TuckerBCDRegularizerSearch", "tucker_v2", "srt_gmlm"):
        return expected_tucker_model_names(model_cfg.get("ldas_ranges", []))
    return [MODEL_DISPLAY_NAMES.get(m_name, m_name)]


def run_single_task(
    data_dir: str,
    cardinality: int,
    seed: int,
    n_train: int,
    model_key: str,
    model_cfg: Dict[str, Any],
    selection_metric: str,
    support_threshold: float,
    wandb_kwargs: Optional[Dict[str, Any]],
    device: str,
) -> Tuple[pd.DataFrame, str, str, Dict[str, Any]]:
    """Worker entrypoint: load precomputed split and run one model group."""
    split_data = load_eg1_split(
        data_dir=data_dir,
        cardinality=cardinality,
        seed=seed,
        n_train=n_train,
    )
    control_vars = {
        "seed": int(seed),
        "n_train": int(n_train),
        "cardinality": int(cardinality),
    }

    m_name = str(model_cfg.get("model_name", model_key))
    if m_name in ("TuckerBCDRegularizerSearch", "tucker_v2", "srt_gmlm"):
        df = run_tucker_v2(
            split_data=split_data,
            model_cfg=model_cfg,
            control_vars=control_vars,
            device=device,
            selection_metric=selection_metric,
            support_threshold=support_threshold,
            wandb_kwargs=wandb_kwargs,
        )
    else:
        df = run_vectorized_benchmark_v2(
            model_name=m_name,
            split_data=split_data,
            control_vars=control_vars,
            benchmark_cfg=model_cfg.get("benchmark_cfg", {}),
            selection_metric=selection_metric,
            support_threshold=support_threshold,
        )
    return df, device, model_key, control_vars


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run v2 Python synthetic experiments from pre-generated data/synthetic/eg1/."
    )
    parser.add_argument("--config", type=str, required=True, help="YAML config in configs/ or path.")
    parser.add_argument("--seeds", type=str, required=True, help='Comma-separated seeds, e.g. "1,10,20".')
    parser.add_argument(
        "--n-train",
        type=str,
        default=None,
        help='Optional comma-separated n_train subset, e.g. "400" or "400,800".',
    )
    parser.add_argument(
        "--models",
        type=str,
        default=None,
        help='Optional comma-separated model keys to run, e.g. "srt_gmlm" or "lasso,ridge".',
    )
    parser.add_argument("--exp-name", type=str, default=None, help="Override hdr.name.")
    parser.add_argument("--devices", type=str, default=None, help='Comma-separated devices, e.g. "cuda:0,cuda:1".')
    parser.add_argument("--no-dask", action="store_true", help="Run sequentially without Dask.")
    parser.add_argument("--n-workers", type=int, default=None, help="Number of Dask workers.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing output CSV.")
    parser.add_argument("--no-wandb", action="store_true", help="Disable WandB logging.")
    return parser.parse_known_args()


def main():
    args, unknown_args = parse_args()

    script_dir = Path(__file__).resolve().parent
    cfg_path = Path(args.config)
    if not cfg_path.is_file():
        cfg_path = script_dir / "configs" / args.config
    if not cfg_path.is_file():
        print(f"Error: config file not found: {cfg_path}", file=sys.stderr)
        sys.exit(1)

    config = OmegaConf.load(cfg_path)
    if args.exp_name is not None:
        config.hdr.name = args.exp_name
    if unknown_args:
        config = OmegaConf.merge(config, OmegaConf.from_dotlist(unknown_args))
    cfg_obj: Dict[str, Any] = OmegaConf.to_container(config, resolve=True)

    if args.devices is None:
        if torch.cuda.is_available() and torch.cuda.device_count() > 0:
            devices = [f"cuda:{i}" for i in range(torch.cuda.device_count())]
        else:
            devices = ["cpu"]
    else:
        devices = [d.strip() for d in args.devices.split(",")]

    seeds = [int(s.strip()) for s in args.seeds.split(",")]
    n_train_list = (
        [int(n.strip()) for n in args.n_train.split(",")]
        if args.n_train is not None
        else [int(n) for n in cfg_obj["n_train_list"]]
    )
    cardinality = int(cfg_obj["cardinality"])
    data_dir = str(cfg_obj["data_dir"])
    selection_metric = str(cfg_obj.get("selection_metric", "val_au_roc"))
    support_threshold = float(cfg_obj.get("support_threshold", 1e-3))

    results_dir = script_dir / cfg_obj.get("results_subdir", "results/v2")
    results_dir.mkdir(parents=True, exist_ok=True)
    results_file = results_dir / f"{cfg_obj['hdr']['group']}-{cfg_obj['hdr']['name']}_python.csv"

    if args.overwrite and results_file.exists():
        print(f"Overwriting existing results file: {results_file}")
        results_file.unlink()

    completed = load_completed_keys(results_file)

    selected_model_keys = (
        [m.strip() for m in args.models.split(",")]
        if args.models is not None
        else list(cfg_obj["models"].keys())
    )

    use_wandb = (not args.no_wandb) and (os.environ.get("WANDB_MODE", "") != "disabled")

    tucker_jobs = []
    benchmark_jobs = []
    skipped = 0

    for seed, n_train in product(seeds, n_train_list):
        for model_key in selected_model_keys:
            if model_key not in cfg_obj["models"]:
                raise KeyError(f"Model key '{model_key}' not in config models.")
            m_cfg = deepcopy(cfg_obj["models"][model_key])
            exp_names = expected_models_for_key(model_key, m_cfg)

            if all((seed, n_train, mn) in completed for mn in exp_names):
                skipped += 1
                continue

            wandb_kwargs = None
            if use_wandb:
                wandb_kwargs = {
                    "project": cfg_obj["hdr"]["project"],
                    "group": cfg_obj["hdr"]["group"],
                    "name": f"{cfg_obj['hdr']['name']}-s{seed}-n{n_train}-{model_key}",
                    "tags": list(cfg_obj["hdr"].get("tags", [])),
                    "config": {
                        "seed": seed,
                        "n_train": n_train,
                        "cardinality": cardinality,
                        "selection_metric": selection_metric,
                        "support_threshold": support_threshold,
                    },
                    "reinit": "create_new",
                }

            job = (
                data_dir,
                cardinality,
                seed,
                n_train,
                model_key,
                m_cfg,
                selection_metric,
                support_threshold,
                wandb_kwargs,
            )
            m_name = str(m_cfg.get("model_name", model_key))
            if m_name in ("TuckerBCDRegularizerSearch", "tucker_v2", "srt_gmlm"):
                tucker_jobs.append(job)
            else:
                benchmark_jobs.append(job)

    jobs_in_queue = tucker_jobs + benchmark_jobs
    print(
        f"Config: {cfg_path.name} | Output: {results_file.name}\n"
        f"Selection metric: {selection_metric} | Support threshold: {support_threshold}\n"
        f"Queued: {len(jobs_in_queue)} ({len(tucker_jobs)} Tucker, {len(benchmark_jobs)} benchmarks), "
        f"Skipped (already done): {skipped} | Devices: {devices}"
    )

    if not jobs_in_queue:
        print("All requested tasks already completed. Nothing to run.")
        return

    if not args.no_dask and len(devices) > 1:
        try:
            from dask.distributed import Client, as_completed

            num_workers = args.n_workers if args.n_workers is not None else min(len(devices), len(jobs_in_queue))
            client = Client(n_workers=num_workers, threads_per_worker=1)
            print(f"Dask client initialized with {num_workers} worker(s).")

            futures = []
            for i in range(min(len(devices), len(jobs_in_queue))):
                job = jobs_in_queue.pop(0)
                dev = devices[i % len(devices)]
                print(f"[Dispatch] {job[4]} (seed={job[2]}, n_train={job[3]}) on {dev}")
                futures.append(client.submit(run_single_task, *job, dev))

            ac = as_completed(futures)
            for fut in ac:
                df, dev, m_key, c_vars = fut.result()
                if df is not None and len(df) > 0:
                    append_df_to_csv(df, results_file)
                    print(f"[Done] {m_key} on {dev} ({c_vars}) -> +{len(df)} row(s)")
                if jobs_in_queue:
                    next_job = jobs_in_queue.pop(0)
                    print(f"[Dispatch] {next_job[4]} (seed={next_job[2]}, n_train={next_job[3]}) on {dev}")
                    ac.add(client.submit(run_single_task, *next_job, dev))

            client.close()
            print(f"\nCompleted! Results saved to: {results_file}")
            return
        except Exception as exc:
            print(f"Dask execution issue ({exc}); falling back to sequential execution.")

    for job in jobs_in_queue:
        dev = devices[0]
        print(f"\n[Dispatch] {job[4]} (seed={job[2]}, n_train={job[3]}) on {dev}")
        df, _, m_key, c_vars = run_single_task(*job, dev)
        if df is not None and len(df) > 0:
            append_df_to_csv(df, results_file)
            print(f"[Done] {m_key} ({c_vars}) -> +{len(df)} row(s)")

    print(f"\nCompleted! Results saved to: {results_file}")


if __name__ == "__main__":
    load_dotenv()
    if "WANDB_API_KEY" in os.environ and os.environ.get("WANDB_MODE", "") != "disabled":
        os.environ["WANDB_INIT_TIMEOUT"] = "600"
        try:
            wandb.login()
        except Exception:
            pass
    main()
