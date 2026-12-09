"""Aggregate per-task Elastic Net row CSVs into unified per-cardinality CSVs (and merge combined)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import List

import pandas as pd

SYNTH_DIR = Path(__file__).resolve().parents[1]
if str(SYNTH_DIR) not in sys.path:
    sys.path.insert(0, str(SYNTH_DIR))


def merge_combined_for_cardinality(out_dir: Path, cardinality: int) -> pd.DataFrame:
    """Merge all available v2 model-family CSVs (Optuna Tucker, MATLAB TensorReg, ElasticNet)."""
    candidates = [
        out_dir / f"eg1-spltr_logreg_c{cardinality}_v2_optuna_tucker.csv",
        out_dir / f"eg1-spltr_logreg_c{cardinality}_v2_matlab.csv",
        out_dir / f"eg1-spltr_logreg_c{cardinality}_v2_elasticnet.csv",
    ]
    frames: List[pd.DataFrame] = []
    for path in candidates:
        if path.is_file():
            df_part = pd.read_csv(path)
            if len(df_part) > 0:
                frames.append(df_part)
    if not frames:
        return pd.DataFrame()

    combined = pd.concat(frames, ignore_index=True)
    combined = combined.drop_duplicates(
        subset=["seed", "n_train", "cardinality", "Model"], keep="last"
    )
    combined = combined.sort_values(["Model", "seed", "n_train"]).reset_index(drop=True)
    out_all = out_dir / f"eg1-spltr_logreg_c{cardinality}_v2_combined.csv"
    combined.to_csv(out_all, index=False)
    print(f"[Merged Combined]   c={cardinality}: {len(combined)} rows -> {out_all.name}")
    return combined


def collect_elasticnet_for_cardinality(
    rows_dir: Path,
    out_dir: Path,
    cardinality: int,
) -> pd.DataFrame:
    pattern = f"Vectorized-ElasticNet_c{cardinality}_s*_n*.csv"
    csv_files = sorted(rows_dir.glob(pattern))
    if not csv_files:
        print(f"[Warn] No ElasticNet row CSVs found for c={cardinality} in {rows_dir}")
        merge_combined_for_cardinality(out_dir, cardinality)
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
    out_en = out_dir / f"eg1-spltr_logreg_c{cardinality}_v2_elasticnet.csv"
    df.to_csv(out_en, index=False)
    print(f"[Collected ENet]    c={cardinality}: {len(df)} rows -> {out_en.name}")

    merge_combined_for_cardinality(out_dir, cardinality)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Collect per-task Elastic Net CSVs into unified tables."
    )
    parser.add_argument(
        "--rows-dir",
        type=str,
        default=str(SYNTH_DIR / "results/v2/elasticnet_rows"),
    )
    parser.add_argument("--out-dir", type=str, default=str(SYNTH_DIR / "results/v2"))
    parser.add_argument("--cardinalities", type=str, default="4,8,16")
    args = parser.parse_args()

    rows_dir = Path(args.rows_dir)
    out_dir = Path(args.out_dir)
    for c_str in args.cardinalities.split(","):
        collect_elasticnet_for_cardinality(rows_dir, out_dir, int(c_str.strip()))


if __name__ == "__main__":
    main()
