#!/usr/bin/env python3
"""Write ID/RGB/LUV target tables from original direct-mapper outputs.

This is a schema/ID-preservation step. Target LUV and RGB values are taken
unchanged from the mapper's detailed and exported files and joined by ID.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd


def prepare_one(model_dir: Path, output_dir: Path) -> Path:
    data_dir = model_dir / "data"
    details_path = data_dir / "target_colors_detailed.csv"
    if not details_path.is_file():
        legacy_details = sorted(data_dir.glob("target_colors_detailed*.csv"))
        if len(legacy_details) == 1:
            details_path = legacy_details[0]
    rgb_path = data_dir / "new_screen_colors_rgb_in_gamut.tsv"
    if not details_path.is_file() or not rgb_path.is_file():
        raise FileNotFoundError(f"Missing direct-mapper output in {data_dir}")

    details = pd.read_csv(details_path, dtype={"id": "string"})
    rgb = pd.read_csv(rgb_path, sep="\t", dtype={"id": "string"})
    required_details = {"id", "target_L", "target_u", "target_v", "exportable"}
    required_rgb = {"id", "r", "g", "b"}
    if not required_details.issubset(details.columns):
        raise ValueError(f"{details_path} is missing columns: {sorted(required_details - set(details.columns))}")
    if not required_rgb.issubset(rgb.columns):
        raise ValueError(f"{rgb_path} is missing columns: {sorted(required_rgb - set(rgb.columns))}")

    details["id"] = details["id"].str.strip()
    rgb["id"] = rgb["id"].str.strip()
    exportable = details["exportable"].astype(str).str.strip().str.lower().isin({"true", "1", "yes"})
    accepted = details.loc[exportable, ["id", "target_L", "target_u", "target_v"]].copy()
    if accepted["id"].duplicated().any() or rgb["id"].duplicated().any():
        raise ValueError(f"Duplicate target IDs in mapper output for {model_dir.name}")
    if set(accepted["id"]) != set(rgb["id"]):
        raise ValueError(
            f"Accepted target IDs and RGB export IDs differ for {model_dir.name}; "
            "the target table was not written."
        )
    paired = accepted.merge(rgb, on="id", how="inner", validate="one_to_one", sort=False)
    result = paired.rename(columns={
        "id": "ID", "r": "R", "g": "G", "b": "B",
        "target_L": "target_L", "target_u": "target_U", "target_v": "target_V",
    })[["ID", "R", "G", "B", "target_L", "target_U", "target_V"]]
    output_dir.mkdir(parents=True, exist_ok=True)
    destination = output_dir / f"{model_dir.name}_target_LUV.csv"
    result.to_csv(destination, index=False)
    print(f"Wrote {destination}: {len(result)} exportable target IDs")
    return destination


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map-run", required=True, type=Path, help="Batch-map output root.")
    parser.add_argument("--output-folder", type=Path, help="Defaults to <map-run>/target_luv.")
    args = parser.parse_args(argv)
    run = args.map_run.expanduser().resolve()
    output = args.output_folder.expanduser().resolve() if args.output_folder else run / "target_luv"
    models = run / "models"
    if not models.is_dir():
        parser.error(f"No models folder found in map run: {run}")
    summary_path = run / "batch_summary.csv"
    model_dirs = sorted(path for path in models.iterdir() if path.is_dir())
    if summary_path.is_file():
        summary = pd.read_csv(summary_path, dtype=str, keep_default_na=False)
        if not {"model", "status"}.issubset(summary.columns):
            parser.error(f"Batch summary has no model/status columns: {summary_path}")
        successful = set(summary.loc[summary["status"].str.lower().eq("ok"), "model"])
        failed = sorted(set(summary["model"]) - successful)
        for name in failed:
            print(f"SKIP model with unsuccessful mapping status: {name}")
        model_dirs = [path for path in model_dirs if path.name in successful]
    succeeded = errors = 0
    for model_dir in model_dirs:
        try:
            prepare_one(model_dir, output)
            succeeded += 1
        except Exception as exc:
            errors += 1
            print(f"ERROR preparing {model_dir.name}: {type(exc).__name__}: {exc}", file=sys.stderr)
    print(f"Prepared {succeeded} target LUV files; {errors} errors. Folder: {output}")
    return 1 if errors or not succeeded else 0


if __name__ == "__main__":
    raise SystemExit(main())
