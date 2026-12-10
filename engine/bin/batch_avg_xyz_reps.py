#!/usr/bin/env python3
"""Batch-average XYZ CSVs using the original avg_xyz_reps_csv.py.

Requires Python 3.9+ and pandas. Put this script beside avg_xyz_reps_csv.py,
or use --averager /path/to/avg_xyz_reps_csv.py.

Run from your project root:
    python bin/batch_avg_xyz_reps_csv.py --input ./XYZ --output ./XYZ_averaged

The script scans subfolders recursively. With one input root, it preserves
the paths beneath that root, for example:
    XYZ/hex_lattice/hex_samples/colors_XYZ.csv
    -> XYZ_averaged/hex_lattice/hex_samples/colors_XYZ_averaged.csv

You may supply multiple roots after --input (also named --input-folders).
For multiple roots, each root's folder name is retained in the output, e.g.
--input ./XYZ/hex_lattice ./XYZ/sobol produces hex_lattice/ and sobol/ folders.
Repeated or nested input roots are scanned only once.

Each input CSV is averaged independently by the ORIGINAL average_xyz_reps()
function. This wrapper does not combine files or change its calculations.
Output columns: rep,id,r,g,b,X,Y,Z. The original function sets rep=average.

Existing outputs are skipped unless --overwrite is supplied. Use --dry-run
to preview paths without loading the averaging script or creating files.
Exit codes: 0=success, 1=file errors or no compatible inputs, 2=setup error.
"""

import argparse
from contextlib import redirect_stdout
import csv
import importlib.util
import io
import os
from pathlib import Path
import sys
import tempfile


REQUIRED_COLUMNS = {"rep", "id", "r", "g", "b", "X", "Y", "Z"}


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
                destination = output / prefix / relative.parent / f"{source.stem}_averaged.csv"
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


def load_averager(path):
    """Load average_xyz_reps() directly from the user's original script."""
    if not path.is_file():
        raise ValueError(
            f"Averaging script not found: {path}. Put avg_xyz_reps_csv.py beside "
            "this batch script or supply --averager /path/to/avg_xyz_reps_csv.py."
        )
    spec = importlib.util.spec_from_file_location("batch_original_xyz_averager", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Cannot load averaging script: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    function = getattr(module, "average_xyz_reps", None)
    if not callable(function):
        raise ValueError(f"{path} does not expose average_xyz_reps()")
    return function


def build_parser():
    parser = argparse.ArgumentParser(
        description="Average repetitions in each XYZ CSV, preserving subfolders.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--input", "--input-folders", dest="input_folders", type=Path, nargs="+", required=True,
        help="One or more folders to scan recursively (e.g. ./XYZ).",
    )
    parser.add_argument("--output", "-o", type=Path, default=Path("/color_outputs/XYZ_averaged"), help="Output root (default: ./XYZ_averaged).")
    parser.add_argument(
        "--averager", type=Path,
        default=Path(__file__).resolve().with_name("avg_xyz_reps_csv.py"),
        help="Path to the original avg_xyz_reps_csv.py (default: beside this batch script).",
    )
    parser.add_argument("--overwrite", action="store_true", help="Replace existing averaged outputs after successful averaging.")
    parser.add_argument("--dry-run", action="store_true", help="Preview planned files without writing any output.")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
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
            pending.append((source, destination))

    if args.dry_run:
        for source, destination in pending:
            print(f"WOULD AVERAGE {source}\n          -> {destination}")
        print(f"Dry run: {len(pending)} planned, {existing} existing, {ignored} incompatible CSVs, {errors} errors.")
        return 1 if errors or not jobs else 0
    if not pending:
        print(f"Nothing to average: {existing} existing outputs, {ignored} incompatible CSVs, {errors} errors.")
        return 1 if errors or not jobs else 0

    try:
        average_xyz_reps = load_averager(args.averager.expanduser().resolve())
    except Exception as exc:
        parser.error(f"Cannot load the averaging function: {exc}")

    averaged_count = 0
    for source, destination in pending:
        try:
            destination.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".avg_xyz_") as directory:
                temporary = Path(directory) / destination.name
                # The original function prints its full table and temporary
                # path. Show one concise status line with the final path instead.
                with redirect_stdout(io.StringIO()):
                    averaged = average_xyz_reps(input_file=source, output_file=temporary)
                os.replace(temporary, destination)
            averaged_count += 1
            print(f"OK {source}\n-> {destination} ({len(averaged)} averaged colors)")
        except Exception as exc:
            errors += 1
            print(f"ERROR averaging {source}: {exc}", file=sys.stderr)

    print(f"Done: {averaged_count} averaged, {existing} existing, {ignored} incompatible CSVs, {errors} errors.")
    print(f"Output folder: {output}")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
