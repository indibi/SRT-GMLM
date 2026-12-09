"""Smoke test & lambda-sensitivity timing benchmark for improved Tucker-GMLM / RT-GMLM / SRT-GMLM.

Evaluates Tucker-GMLM, RT-GMLM, and SRT-GMLM across a sweep of sparsity penalties ``lda``
under both 'strict' (Variant 4) and 'relaxed' (Variant 5) RADA tolerance presets on
pre-generated ``data/synthetic/eg1/`` realizations, saving both summary metrics and full
per-iteration trajectories to JSON for reporting and notebook visualization.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, List

import numpy as np
import torch

SYNTH_DIR = Path(__file__).resolve().parents[1]
if str(SYNTH_DIR) not in sys.path:
    sys.path.insert(0, str(SYNTH_DIR))

from generate_data import load_eg1_split  # noqa: E402
from python_models.optuna_common import fit_and_eval_candidate  # noqa: E402


def _extract_iter_history(model) -> Dict[str, List[float]]:
    """Serialize numeric per-iteration metrics from model.log['iterations']."""
    raw = model.log.get("iterations", {}) if isinstance(model.log, dict) else {}
    hist: Dict[str, List[float]] = {}
    for k, vals in raw.items():
        clean: List[float] = []
        ok = True
        for v in vals:
            if isinstance(v, (int, float, np.integer, np.floating)):
                clean.append(float(v))
            elif hasattr(v, "item") and callable(v.item):
                clean.append(float(v.item()))
            else:
                ok = False
                break
        if ok and clean:
            hist[k] = clean
    return hist


def run_smoke_suite_for_n_train(
    data_dir: str,
    cardinality: int,
    seed: int,
    n_train: int,
    device: str,
    out_json: Path,
    max_it: int = 30,
    tau_val: float = 1e-2,
    lda_grid: List[float] | None = None,
    presets: List[str] | None = None,
) -> Dict[str, Any]:
    lda_grid = lda_grid or [1e-4, 1e-3, 5e-3, 1e-2, 2e-2, 5e-2, 1e-1]
    presets = presets or ["strict", "relaxed"]
    split_data = load_eg1_split(data_dir=data_dir, cardinality=cardinality, seed=seed, n_train=n_train)
    ranks = tuple(int(r) for r in split_data["ranks"])

    gpu_name = torch.cuda.get_device_name(device) if device.startswith("cuda") else "CPU"
    print(f"[Start] c={cardinality}, s={seed}, n_train={n_train} on {device} ({gpu_name})")

    # Warm up CUDA allocator/kernels so first-run timings aren't skewed by context init
    if device.startswith("cuda"):
        _ = torch.zeros(1, device=device)
        torch.cuda.synchronize(device)

    records: List[Dict[str, Any]] = []
    bcd_overrides = {"max_it": int(max_it), "max_time": 600.0}

    for preset in presets:
        configs = [
            ("Tucker-GMLM", 0.0, [0.0, 0.0, 0.0]),
            ("RT-GMLM", tau_val, [0.0, 0.0, 0.0]),
        ] + [
            ("SRT-GMLM", tau_val, [float(lda), float(lda), 0.0]) for lda in lda_grid
        ]

        for model_name, tau, ldas in configs:
            model, metrics, elapsed = fit_and_eval_candidate(
                split_data=split_data,
                ranks=ranks,
                tau=tau,
                ldas=ldas,
                device=device,
                seed=seed,
                preset=preset,
                retraction="qr",
                support_threshold=1e-3,
                bcd_overrides=bcd_overrides,
            )
            hist = _extract_iter_history(model)
            sweep1_obj = hist["objective"][1] if len(hist.get("objective", [])) > 1 else (
                hist["objective"][0] if hist.get("objective") else float("nan")
            )
            # Extract per-mode RADA subproblem stats if available
            rada_iters_last = {}
            for m_idx in (1, 2, 3):
                sr = model.solver_results.get(f"U_{m_idx}") if hasattr(model, "solver_results") else None
                if sr is not None and hasattr(sr, "iterations"):
                    rada_iters_last[f"U_{m_idx}_last_rada_iters"] = int(sr.iterations)

            rec: Dict[str, Any] = {
                "cardinality": int(cardinality),
                "seed": int(seed),
                "n_train": int(n_train),
                "device": device,
                "gpu_name": gpu_name,
                "preset": preset,
                "model": model_name,
                "ranks": list(ranks),
                "tau": float(tau),
                "lda": float(ldas[0]),
                "ldas": [float(x) for x in ldas],
                "max_it": int(max_it),
                "wall_time": float(elapsed),
                "sweep1_objective": float(sweep1_obj),
                **rada_iters_last,
                "metrics": {
                    k: (float(v) if isinstance(v, (int, float, np.integer, np.floating)) and np.isfinite(v) else None)
                    for k, v in metrics.items()
                },
                "history": hist,
            }
            records.append(rec)
            print(
                f"  [n={n_train:4d} | {preset:7s} | {model_name:11s} | lda={ldas[0]:7.4g}] "
                f"time={elapsed:6.2f}s | iters={metrics['n_bcd_iters']:2d} | "
                f"obj={metrics['final_objective']:.4f} | val_auc={metrics['val_au_roc']:.4f} | "
                f"test_auc={metrics['test_au_roc']:.4f} | supp_f1={metrics.get('mean_sparse_supp_f1', np.nan):.3f} | "
                f"U1/U2_nnz={metrics.get('U_1_nnz_ratio', np.nan):.2f}/{metrics.get('U_2_nnz_ratio', np.nan):.2f}",
                flush=True,
            )

    payload = {
        "cardinality": int(cardinality),
        "seed": int(seed),
        "n_train": int(n_train),
        "device": device,
        "gpu_name": gpu_name,
        "max_it": int(max_it),
        "tau": float(tau_val),
        "lda_grid": [float(x) for x in lda_grid],
        "presets": presets,
        "records": records,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2))
    print(f"[Saved] {out_json}")
    return payload


def main():
    parser = argparse.ArgumentParser(description="Smoke-test improved Tucker/RT/SRT-GMLM across lda values.")
    parser.add_argument("--data-dir", type=str, default="data/synthetic/eg1")
    parser.add_argument("--cardinality", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--n-train", type=int, required=True)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--max-it", type=int, default=30)
    parser.add_argument("--tau", type=float, default=1e-2)
    parser.add_argument("--out-json", type=str, required=True)
    args = parser.parse_args()

    run_smoke_suite_for_n_train(
        data_dir=args.data_dir,
        cardinality=args.cardinality,
        seed=args.seed,
        n_train=args.n_train,
        device=args.device,
        out_json=Path(args.out_json),
        max_it=args.max_it,
        tau_val=args.tau,
    )


if __name__ == "__main__":
    main()
