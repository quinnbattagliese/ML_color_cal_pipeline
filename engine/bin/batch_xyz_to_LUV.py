#!/usr/bin/env python3
"""Batch-convert averaged XYZ CSVs to L*u*v* using avg_xyz_to_LUV.py.

Requires Python 3.9+, numpy and pandas. Put this script beside the original
avg_xyz_to_LUV.py, or supply --converter /path/to/avg_xyz_to_LUV.py.

Run from your project root with each file's white row:
    python bin/batch_xyz_to_LUV.py --input ./XYZ/averaged_XYZ --output ./LUV

Or apply the same explicit XYZ white point to every file:
    python bin/batch_xyz_to_LUV.py --input ./XYZ/averaged_XYZ --output ./LUV \
        --white-point Xn Yn Zn
    (Replace Xn, Yn and Zn with numeric values on the input XYZ scale.)

By default, each file supplies its own white point from its unique row with
id=1 and r=g=b=255. You can instead pass --white-point Xn Yn Zn to apply one
explicit XYZ white point to every file. The XYZ values must use the same scale
as the input data. Without --white-point, a missing, duplicate or invalid white
row is reported as a file error; the batch continues with other files. The
white row remains in the converted output.

The script scans subfolders recursively. With one input root it preserves
paths beneath that root, for example:
    XYZ/averaged_XYZ/hex_lattice/hex_samples/colors_XYZ_averaged.csv
    -> LUV/hex_lattice/hex_samples/colors_XYZ_averaged_LUV.csv

You may supply multiple roots after --input (also named --input-folders).
For multiple roots, each root's folder name is retained in the output.
Repeated or nested input roots are scanned only once. The specified output
folder is excluded from the scan, including when it is inside the input tree.

Each CSV is converted independently by the ORIGINAL convert_xyz_csv_to_luv()
function. This wrapper does not change its calculations or average the data.
The original function drops rows with missing/nonnumeric XYZ and writes three
columns WITHOUT HEADERS: L*, u*, v*. Color IDs and RGB are not saved in LUV CSVs.

Existing outputs are skipped unless --overwrite is supplied. Use --overwrite
to regenerate results previously made with a global white point. Use --dry-run
to preview paths and the selected white point without loading the conversion
script or creating files.
Exit codes: 0=success, 1=file errors or no compatible inputs, 2=setup error.
"""

import argparse
from contextlib import redirect_stdout
import csv
import importlib.util
import io
import math
import os
from pathlib import Path
import sys
import tempfile


REQUIRED_COLUMNS = {"id", "r", "g", "b", "X", "Y", "Z"}


def validate_white_point(values):
    """Validate and normalize an XYZ reference white (Xn, Yn, Zn)."""
    white = tuple(float(value) for value in values)
    if len(white) != 3:
        raise ValueError("White point must contain exactly three XYZ values: Xn, Yn and Zn.")
    if not all(math.isfinite(value) for value in white):
        raise ValueError("White-point XYZ values must be finite numbers.")
    if white[0] < 0 or white[1] <= 0 or white[2] < 0:
        raise ValueError("White-point XYZ must have Xn >= 0, Yn > 0 and Zn >= 0.")
    denominator = white[0] + 15 * white[1] + 3 * white[2]
    if not math.isfinite(denominator) or denominator <= 0:
        raise ValueError("White point must have a finite, positive Xn + 15Yn + 3Zn.")
    return white


def extract_white_point(input_file):
    """Read this file's reference white from its unique id=1, RGB=255 row.

    Match the ID value, not the row position. Numeric forms such as 1, 01,
    and 1.0 are accepted. The original file and converter remain unchanged.
    """
    import pandas as pd

    data = pd.read_csv(input_file)
    data.columns = [str(column).strip() for column in data.columns]
    missing = REQUIRED_COLUMNS - set(data.columns)
    if missing:
        raise ValueError(f"Cannot extract white point; missing columns: {sorted(missing)}")
    if data.columns.duplicated().any():
        raise ValueError("Cannot extract white point; duplicate column names after trimming whitespace.")

    ids = pd.to_numeric(data["id"], errors="coerce")
    white_rows = data.loc[ids.eq(1)]
    if len(white_rows) != 1:
        raise ValueError(
            f"Expected exactly one white-point row with id=1; found {len(white_rows)}."
        )
    white_row = white_rows.iloc[0]
    rgb = pd.to_numeric(white_row[["r", "g", "b"]], errors="coerce")
    if not rgb.eq(255).all():
        raise ValueError(
            "The row with id=1 must have RGB=(255, 255, 255); "
            f"found {tuple(white_row[column] for column in ['r', 'g', 'b'])}."
        )

    values = pd.to_numeric(white_row[["X", "Y", "Z"]], errors="coerce")
    return validate_white_point(values)


def iter_csvs(root, output):
    """Walk subfolders, excluding the output tree and symbolic links."""
    def walk_error(error):
        raise error

    for directory, dirs, files in os.walk(root, followlinks=False, onerror=walk_error):
        dirs[:] = sorted(
            name for name in dirs
            if not (Path(directory) / name).is_symlink()
            and (Path(directory) / name).resolve() != output
        )
        for name in sorted(files):
            path = Path(directory) / name
            if path.suffix.lower() == ".csv" and not path.is_symlink():
                yield path


def make_plan(roots, output):
    """Inspect headers and determine all destinations before writing files."""
    jobs, destinations = [], {}
    ignored = errors = 0
    for root in roots:
        prefix = Path(root.name) if len(roots) > 1 else Path()
        try:
            for source in iter_csvs(root, output):
                try:
                    with source.open(newline="", encoding="utf-8-sig") as handle:
                        header = [name.strip() for name in next(csv.reader(handle), [])]
                    missing = REQUIRED_COLUMNS - set(header)
                    if missing:
                        print(
                            f"SKIP incompatible CSV: {source}\n"
                            f"  Missing columns: {sorted(missing)}; found headers: {header}"
                        )
                        ignored += 1
                        continue
                    duplicates = sorted(name for name in REQUIRED_COLUMNS if header.count(name) > 1)
                    if duplicates:
                        raise ValueError(f"Duplicate required columns: {duplicates}")
                except (OSError, UnicodeError, csv.Error, ValueError) as exc:
                    print(f"ERROR reading {source}: {exc}", file=sys.stderr)
                    errors += 1
                    continue

                relative = source.relative_to(root)
                destination = output / prefix / relative.parent / f"{source.stem}_LUV.csv"
                key = str(destination).casefold()
                if key in destinations:
                    raise ValueError(
                        f"Output collision: {source} and {destinations[key]} map to {destination}"
                    )
                destinations[key] = source
                jobs.append((source, destination))
        except OSError as exc:
            print(f"ERROR scanning {root}: {exc}", file=sys.stderr)
            errors += 1
    return jobs, ignored, errors


def load_converter(path):
    """Load convert_xyz_csv_to_luv() directly from the user's original script."""
    if not path.is_file():
        raise ValueError(
            f"Conversion script not found: {path}. Put avg_xyz_to_LUV.py beside "
            "this batch script or supply --converter /path/to/avg_xyz_to_LUV.py."
        )
    spec = importlib.util.spec_from_file_location("batch_original_xyz_to_luv", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Cannot load conversion script: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    function = getattr(module, "convert_xyz_csv_to_luv", None)
    if not callable(function):
        raise ValueError(f"{path} does not expose convert_xyz_csv_to_luv()")
    return function


def build_parser():
    parser = argparse.ArgumentParser(
        description="Convert XYZ CSVs to L*u*v* using per-file or explicit XYZ white points.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--input", "--input-folders", dest="input_folders", type=Path, nargs="+", required=True,
        help="Averaged XYZ folders to scan recursively (e.g. ./XYZ/averaged_XYZ).",
    )
    parser.add_argument("--output", "-o", type=Path, default=Path("LUV"), help="Output root (default: ./LUV).")
    parser.add_argument(
        "--white-point", type=float, nargs=3, metavar=("XN", "YN", "ZN"),
        help="Explicit XYZ white point for every file; overrides per-file id=1, RGB=(255,255,255) lookup.",
    )
    parser.add_argument(
        "--converter", type=Path,
        default=Path(__file__).resolve().with_name("avg_xyz_to_LUV.py"),
        help="Path to the original avg_xyz_to_LUV.py (default: beside this batch script).",
    )
    parser.add_argument("--overwrite", action="store_true", help="Replace existing LUV outputs after successful conversion.")
    parser.add_argument("--dry-run", action="store_true", help="Preview planned files without writing any output.")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        explicit_white = (
            validate_white_point(args.white_point)
            if args.white_point is not None
            else None
        )
    except ValueError as exc:
        parser.error(f"Invalid --white-point: {exc}")
    output = args.output.expanduser().resolve()
    roots = list(dict.fromkeys(path.expanduser().resolve() for path in args.input_folders))
    for root in roots:
        if not root.is_dir():
            parser.error(f"Input folder does not exist: {root}")
        if root == output or output in root.parents:
            parser.error(f"Input folder must not be inside the output folder: {root}")
    # A listed parent already includes its listed descendants.
    roots = [root for root in roots if not any(other in root.parents for other in roots)]
    names = [root.name.casefold() for root in roots]
    if len(names) != len(set(names)):
        parser.error("Multiple input folders must have different names; supply their common parent or run them separately.")

    try:
        jobs, ignored, errors = make_plan(roots, output)
    except ValueError as exc:
        parser.error(str(exc))
    pending, existing = [], 0
    for source, destination in jobs:
        if destination.exists() and not args.overwrite:
            print(f"SKIP existing output: {destination}")
            existing += 1
        else:
            try:
                white = (
                    explicit_white
                    if explicit_white is not None
                    else extract_white_point(source)
                )
                pending.append((source, destination, white))
            except Exception as exc:
                errors += 1
                print(f"ERROR extracting white point from {source}: {exc}", file=sys.stderr)

    if args.dry_run:
        for source, destination, white in pending:
            print(
                f"WOULD CONVERT {source}\n"
                f"  White point: Xn={white[0]}, Yn={white[1]}, Zn={white[2]}\n"
                f"          -> {destination}"
            )
        print(f"Dry run: {len(pending)} planned, {existing} existing, {ignored} incompatible CSVs, {errors} errors.")
        return 1 if errors or not jobs else 0
    if not pending:
        print(f"Nothing to convert: {existing} existing outputs, {ignored} incompatible CSVs, {errors} errors.")
        return 1 if errors or not jobs else 0

    try:
        convert_xyz_csv_to_luv = load_converter(args.converter.expanduser().resolve())
    except Exception as exc:
        parser.error(f"Cannot load the conversion function: {exc}")

    converted_count = 0
    for source, destination, white in pending:
        try:
            print(f"White point for {source}: Xn={white[0]}, Yn={white[1]}, Zn={white[2]}")
            destination.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".luv_conversion_") as directory:
                temporary = Path(directory) / destination.name
                # The original function prints its full table and temporary
                # path. Show one concise status line with the final path instead.
                with redirect_stdout(io.StringIO()):
                    luv = convert_xyz_csv_to_luv(
                        input_file=source,
                        output_file=temporary,
                        white_x=white[0],
                        white_y=white[1],
                        white_z=white[2],
                    )
                os.replace(temporary, destination)
            converted_count += 1
            print(f"OK {source}\n-> {destination} ({len(luv)} converted colors)")
        except Exception as exc:
            errors += 1
            print(f"ERROR converting {source}: {exc}", file=sys.stderr)

    print(f"Done: {converted_count} converted, {existing} existing, {ignored} incompatible CSVs, {errors} errors.")
    print(f"Output folder: {output}")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
