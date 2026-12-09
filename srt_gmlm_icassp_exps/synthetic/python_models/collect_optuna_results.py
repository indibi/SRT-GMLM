"""Aggregate per-task Optuna row CSVs into unified per-cardinality CSVs (and merge MATLAB)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import List

import pandas as pd

SYNTH_DIR = Path(__file__).resolve().parents[1]
if str(SYNTH_DIR) not in sys.path:
    sys.path.insert(0, str(SYNTH_DIR))


def collect_optuna_for_cardinality(
    rows_dir: Path,
    out_dir: Path,
    cardinality: int,
) -> pd.DataFrame:
    pattern = f"*_c{cardinality}_s*_n*.csv"
    csv_files = sorted(rows_dir.glob(pattern))
    if not csv_files:
        print(f"[Warn] No Optuna row CSVs found for c={cardinality} in {rows_dir}")
        return pd.DataFrame()

    frames: List[pd.DataFrame] = []
    for cf in csv_files:
        try:
            df_part = pd.read_csv(cf)
            if len(df_part) > 0:
                frames.append(df_part)
        except Exception as exc:
            print(f"[Warn] Failed reading {cf.name}: {exc}")

    if not frames:
        return pd.DataFrame()

    df = pd.concat(frames, ignore_index=True)
    df = df.drop_duplicates(subset=["seed", "n_train", "cardinality", "Model"], keep="last")
    df = df.sort_values(["Model", "seed", "n_train"]).reset_index(drop=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    out_py = out_dir / f"eg1-spltr_logreg_c{cardinality}_v2_optuna_tucker.csv"
    df.to_csv(out_py, index=False)
    print(f"[Collected Optuna] c={cardinality}: {len(df)} rows -> {out_py.name}")

    # Merge all available v2 families (Optuna Tucker, MATLAB TensorReg, ElasticNet)
    from python_models.collect_elasticnet_results import merge_combined_for_cardinality

    merge_combined_for_cardinality(out_dir, cardinality)

    return df


def main():
    parser = argparse.ArgumentParser(description="Collect per-task Optuna CSVs into unified tables.")
    parser.add_argument("--rows-dir", type=str, default=str(SYNTH_DIR / "results/v2/optuna_rows"))
    parser.add_argument("--out-dir", type=str, default=str(SYNTH_DIR / "results/v2"))
    parser.add_argument("--cardinalities", type=str, default="4,8,16")
    args = parser.parse_args()

    rows_dir = Path(args.rows_dir)
    out_dir = Path(args.out_dir)
    for c_str in args.cardinalities.split(","):
        collect_optuna_for_cardinality(rows_dir, out_dir, int(c_str.strip()))


if __name__ == "__main__":
    main()
