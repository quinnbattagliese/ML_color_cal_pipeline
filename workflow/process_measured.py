#!/usr/bin/env python3
"""Run the existing SPD/XYZ, averaging, and XYZ-to-LUV functions in sequence.

This is an orchestration and file-format wrapper only. It calls the original
conversion functions under engine/bin without changing their calculations.
The final measured LUV CSV adds the IDs and RGB values back to the converter's
headerless LUV output so the existing error script can pair rows by ID.
"""

from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import csv
import io
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ENGINE_BIN = ROOT / "engine" / "bin"
sys.path.insert(0, str(ENGINE_BIN))

from spd2xyz import convert_spd_csv_to_xyz  # noqa: E402
from avg_xyz_reps_csv import average_xyz_reps  # noqa: E402
from avg_xyz_to_LUV import convert_xyz_csv_to_luv  # noqa: E402

SPD_COLUMNS = {"rep", "id", "r", "g", "b", "nm", "power"}
XYZ_COLUMNS = {"rep", "id", "r", "g", "b", "X", "Y", "Z"}


def canonical_tag(path: Path) -> str:
    """Remove common processing suffixes to make target/measured names pair."""
    value = path.stem
    suffixes = (
        "_rgb_recorded_spectra_xyz", "_recorded_spectra_xyz",
        "_rgb_recorded_spectra", "_recorded_spectra", "_measured_spectra",
        "_xyz_averaged", "_averaged_xyz", "_error_results",
        "_target_luv", "_measured_luv", "_target_luv_with_ids",
        "_luv_with_target_ids", "_with_target_ids", "_target_luv",
        "_measured", "_spectra", "_luv", "_xyz", "_rgb",
    )
    changed = True
    while changed:
        changed = False
        lower = value.lower()
        for suffix in suffixes:
            if lower.endswith(suffix):
                value = value[: -len(suffix)]
                changed = True
                break
    value = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("_.-")
    if not value:
        raise ValueError(f"Cannot determine an output label from filename: {path.name}")
    return value


def inspect_schema(path: Path) -> tuple[str, list[str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        headers = next(csv.reader(handle), [])
    columns = {name.strip() for name in headers}
    if SPD_COLUMNS.issubset(columns):
        return "spectra", headers
    if XYZ_COLUMNS.issubset(columns):
        return "xyz", headers
    return "unsupported", headers


def find_inputs(source: Path, output: Path) -> list[Path]:
    if source.is_file():
        if source.suffix.lower() != ".csv":
            raise ValueError("Choose one spectra/XYZ CSV file or a folder containing CSV files.")
        return [source]
    if not source.is_dir():
        raise ValueError(f"Input does not exist: {source}")
    if source == output or source in output.parents:
        raise ValueError("Choose an output folder outside the input folder.")
    files = []
    for directory, dirs, names in os.walk(source, followlinks=False):
        directory_path = Path(directory)
        dirs[:] = sorted(
            name for name in dirs
            if not (directory_path / name).is_symlink()
            and (directory_path / name).resolve() != output
        )
        files.extend(
            directory_path / name for name in sorted(names)
            if Path(name).suffix.lower() == ".csv"
            and not (directory_path / name).is_symlink()
        )
    return files


def process_one(
    source: Path,
    tag: str,
    output_root: Path,
    white_point: tuple[float, float, float],
    cmf: str,
    cmf_file: Path,
    requested_kind: str,
) -> dict[str, object]:
    kind, headers = inspect_schema(source)
    if kind == "unsupported":
        raise ValueError(f"Unsupported CSV columns in {source}: {headers}")
    if requested_kind != "auto" and kind != requested_kind:
        raise ValueError(f"{source} is {kind}, but input kind was set to {requested_kind}.")

    xyz_dir = output_root / "02_xyz"
    avg_dir = output_root / "03_xyz_averaged"
    luv_dir = output_root / "04_luv_measured"
    for folder in (xyz_dir, avg_dir, luv_dir):
        folder.mkdir(parents=True, exist_ok=True)

    xyz_path = xyz_dir / f"{tag}_XYZ.csv"
    averaged_path = avg_dir / f"{tag}_XYZ_averaged.csv"
    measured_luv_path = luv_dir / f"{tag}_measured_LUV.csv"
    existing = [path for path in (xyz_path, averaged_path, measured_luv_path) if path.exists()]
    if existing:
        raise FileExistsError(
            "Refusing to replace previous workflow outputs: "
            + "; ".join(str(path) for path in existing)
        )

    if kind == "spectra":
        convert_spd_csv_to_xyz(
            input_file=source,
            output_file=xyz_path,
            cmf=cmf,
            cmf_file=cmf_file,
        )
    else:
        # The original XYZ converter is not needed for an XYZ input.
        xyz_path.write_bytes(source.read_bytes())

    with redirect_stdout(io.StringIO()):
        averaged = average_xyz_reps(input_file=xyz_path, output_file=averaged_path)

    # Keep the original XYZ-to-LUV calculations and its headerless output.
    with tempfile.TemporaryDirectory(prefix=".luv_rows_", dir=luv_dir) as temp_dir:
        luv_values_path = Path(temp_dir) / "luv_values.csv"
        with redirect_stdout(io.StringIO()):
            convert_xyz_csv_to_luv(
                input_file=averaged_path,
                output_file=luv_values_path,
                white_x=white_point[0],
                white_y=white_point[1],
                white_z=white_point[2],
            )
        luv_values = pd.read_csv(luv_values_path, header=None, names=["L", "U", "V"])

    if len(averaged) != len(luv_values):
        raise ValueError(
            f"ID preservation stopped for {source}: {len(averaged)} averaged XYZ rows, "
            f"but the original LUV converter returned {len(luv_values)} rows."
        )

    measured = pd.DataFrame({
        "ID": averaged["id"].to_numpy(),
        "R": averaged["r"].to_numpy(),
        "G": averaged["g"].to_numpy(),
        "B": averaged["b"].to_numpy(),
        "L": luv_values["L"].to_numpy(),
        "U": luv_values["U"].to_numpy(),
        "V": luv_values["V"].to_numpy(),
    })
    measured.to_csv(measured_luv_path, index=False)
    return {
        "source": str(source.resolve()),
        "input_kind": kind,
        "label": tag,
        "n_xyz_averaged": int(len(averaged)),
        "xyz_file": str(xyz_path.resolve()),
        "averaged_xyz_file": str(averaged_path.resolve()),
        "measured_luv_file": str(measured_luv_path.resolve()),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="One CSV or a folder of CSV files.")
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--white-point", required=True, nargs=3, type=float, metavar=("XN", "YN", "ZN"))
    parser.add_argument("--cmf", default="cie_judd", help="CMF accepted by the original SPD converter (default: cie_judd).")
    parser.add_argument("--cmf-file", type=Path, default=ROOT / "engine" / "color_matching_functions" / "ciexyzj.txt")
    parser.add_argument("--input-kind", choices=("auto", "spectra", "xyz"), default="auto")
    parser.add_argument("--label", help="Optional output label; use only when --input is one file.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    source = args.input.expanduser().resolve()
    output = args.output_root.expanduser().resolve()
    cmf_file = args.cmf_file.expanduser().resolve()
    if (not all(math.isfinite(value) and value >= 0 for value in args.white_point)
            or args.white_point[1] <= 0):
        raise SystemExit("White point must contain finite, nonnegative XYZ values with Yn > 0.")
    if not cmf_file.is_file():
        raise SystemExit(f"CMF file not found: {cmf_file}")
    if args.label and not source.is_file():
        raise SystemExit("--label can be used only when --input is one file.")

    try:
        files = find_inputs(source, output)
        if not files:
            raise ValueError(f"No CSV files found in {source}")
        output.mkdir(parents=True, exist_ok=True)
        jobs: list[tuple[Path, str]] = []
        tags: dict[str, Path] = {}
        for path in files:
            kind, headers = inspect_schema(path)
            if kind == "unsupported":
                print(f"SKIP unsupported CSV: {path} (columns: {headers})")
                continue
            if args.input_kind != "auto" and kind != args.input_kind:
                print(f"SKIP {kind} CSV (input kind is {args.input_kind}): {path}")
                continue
            tag = args.label if args.label and source.is_file() else canonical_tag(path)
            key = tag.casefold()
            if key in tags:
                raise ValueError(
                    f"Two input files map to output label {tag!r}: {tags[key]} and {path}. "
                    "Choose a folder with unique model filenames or process the files separately."
                )
            tags[key] = path
            jobs.append((path, tag))
        if not jobs:
            raise ValueError("No supported spectra or XYZ CSVs were selected.")

        records = []
        errors = 0
        for path, tag in jobs:
            try:
                record = process_one(
                    path, tag, output, tuple(args.white_point), args.cmf, cmf_file,
                    args.input_kind,
                )
                records.append(record)
                print(f"OK {path}\n-> {record['measured_luv_file']} ({record['n_xyz_averaged']} IDs)")
            except Exception as exc:
                errors += 1
                print(f"ERROR processing {path}: {type(exc).__name__}: {exc}", file=sys.stderr)

        manifest = {
            "input_root": str(source),
            "white_point_xyz": list(args.white_point),
            "cmf": args.cmf,
            "cmf_file": str(cmf_file),
            "records": records,
            "errors": errors,
        }
        (output / "process_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(f"Finished: {len(records)} converted, {errors} errors. LUV folder: {output / '04_luv_measured'}")
        return 1 if errors else 0
    except (OSError, ValueError, csv.Error, pd.errors.ParserError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
