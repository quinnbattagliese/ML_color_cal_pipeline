#!/usr/bin/env python3
"""Batch-convert spectra CSVs using the accompanying spd2xyz.py.

Requires Python 3.9+ and the converter's dependencies: numpy, pandas, scipy.
Place this file beside spd2xyz.py, or supply --converter /path/to/spd2xyz.py.

Automatic method detection (hex/hex_lattice/hexagonal and sobol in names):
    python batch_spd2xyz.py folder1 folder2 --cmf-file color_matching_functions/ciexyz31.txt

Explicitly assign folders, regardless of their names:
    python batch_spd2xyz.py --hex-folders folder1 folder2 --sobol-folders folder3 \
        --cmf-file color_matching_functions/ciexyz31.txt --output XYZ

Output: XYZ/<hex_lattice|sobol>/<input-folder>/<relative-path>/<stem>_XYZ.csv
The source hierarchy is retained. Equal input-folder names receive a stable
path-derived suffix. Existing outputs are skipped unless --overwrite is used.

Only CSVs with rep,id,r,g,b,nm,power headers are processed. The original
converter performs all calculations, preserving repetitions and color IDs;
this script does not average repetitions or convert XYZ to L*u*v*.

Use --dry-run to preview without loading the converter or writing files.
Exit codes: 0 = success (including existing-output skips), 1 = one or more
input/conversion failures or unclassified spectra, 2 = setup/argument error.
"""

import argparse
import csv
import hashlib
import importlib.util
import os
from pathlib import Path
import re
import sys
import tempfile


REQUIRED_COLUMNS = {"rep", "id", "r", "g", "b", "nm", "power"}
METHODS = ("hex_lattice", "sobol")


def infer_method(source, root):
    """Use the nearest named folder first, then the file, then root ancestors.

    A folder or filename mentioning both methods is ambiguous. Explicit
    --hex-folders / --sobol-folders assignments bypass inference entirely.
    """
    relative = source.relative_to(root)
    names = [*reversed(relative.parts[:-1]), root.name, source.stem]
    names.extend(parent.name for parent in root.parents)
    for name in names:
        # Also recognize CamelCase names such as HexLattice and SobolSamples.
        split_name = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name)
        tokens = set(re.findall(r"[a-z]+", split_name.lower()))
        compact = re.sub(r"[^a-z]", "", name.lower())
        is_hex = bool(tokens & {"hex", "hexagonal", "hexlattice", "hexlattixe"})
        is_hex = is_hex or compact.startswith(("hexlattice", "hexagonal", "hexlattixe"))
        is_sobol = "sobol" in tokens or compact.startswith("sobol")
        if is_hex and is_sobol:
            return None
        if is_hex:
            return "hex_lattice"
        if is_sobol:
            return "sobol"
    return None


def spectra_csvs(root, output):
    """Walk recursively, pruning the destination tree and directory symlinks."""
    def walk_error(error):
        raise error

    for directory, dirs, files in os.walk(root, followlinks=False, onerror=walk_error):
        dirs[:] = sorted(
            name for name in dirs
            if not (Path(directory) / name).is_symlink()
            and (Path(directory) / name).resolve() != output
        )
        for name in sorted(files):
            source = Path(directory) / name
            if source.suffix.lower() == ".csv" and not source.is_symlink():
                yield source


def make_plan(inputs, output):
    """Check headers and map each unique source to its output before converting."""
    roots = list(dict.fromkeys(root for root, _ in inputs))
    labels = {}
    for root in roots:
        label = root.name or "root"
        if sum((other.name or "root").casefold() == label.casefold() for other in roots) > 1:
            label += "_" + hashlib.sha256(str(root).encode()).hexdigest()[:8]
        labels[root] = label

    jobs, seen, destinations = [], {}, {}
    errors = ignored = 0
    for root, assigned_method in inputs:
        try:
            for source in spectra_csvs(root, output):
                if source in seen:
                    if assigned_method is not None and seen[source] not in (None, assigned_method):
                        raise ValueError(f"Conflicting method assignments for {source}")
                    continue
                # Read only the header; the original converter reads the data.
                try:
                    with source.open(newline="", encoding="utf-8-sig") as handle:
                        header = next(csv.reader(handle), [])
                    if not REQUIRED_COLUMNS.issubset(header):
                        print(f"SKIP non-spectra CSV: {source}")
                        ignored += 1
                        seen[source] = None
                        continue
                except (OSError, UnicodeError, csv.Error) as exc:
                    print(f"ERROR reading {source}: {exc}", file=sys.stderr)
                    errors += 1
                    continue

                method = assigned_method or infer_method(source, root)
                if method is None:
                    print(
                        f"ERROR cannot determine hex_lattice or sobol for {source}. "
                        "Assign its folder with --hex-folders or --sobol-folders.",
                        file=sys.stderr,
                    )
                    errors += 1
                    continue
                seen[source] = method

                relative = source.relative_to(root)
                destination = (
                    output / method / labels[root] / relative.parent
                    / f"{source.stem}_XYZ.csv"
                )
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
    if not path.is_file():
        raise ValueError(
            f"Converter not found: {path}. Put spd2xyz.py beside this script "
            "or pass --converter /path/to/spd2xyz.py."
        )
    spec = importlib.util.spec_from_file_location("batch_spd2xyz_converter", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Cannot load Python converter: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not callable(getattr(module, "convert_spd_csv_to_xyz", None)):
        raise ValueError(f"{path} does not expose convert_spd_csv_to_xyz()")
    return module


def build_parser():
    parser = argparse.ArgumentParser(
        description="Recursively convert spectra CSVs into XYZ/hex_lattice and XYZ/sobol.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("folders", nargs="*", type=Path, help="Folders with method names in their paths/files.")
    parser.add_argument("--hex-folders", nargs="+", action="extend", type=Path, default=[], help="Folders to treat as hex lattice.")
    parser.add_argument("--sobol-folders", nargs="+", action="extend", type=Path, default=[], help="Folders to treat as Sobol.")
    parser.add_argument("--output", "-o", type=Path, default=Path("color_outputs/XYZ"), help="Output root (default: ./XYZ).")
    parser.add_argument("--converter", type=Path, default=Path(__file__).resolve().with_name("spd2xyz.py"), help="Path to the original spd2xyz.py.")
    parser.add_argument("--cmf-file", type=Path, help="CMF file; otherwise use spd2xyz.py's default path.")
    parser.add_argument("--cmf", default="cie_judd", help="Passed to spd2xyz.py (default: cie_judd).")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing output CSVs after successful conversion.")
    parser.add_argument("--dry-run", action="store_true", help="Show planned conversions without writing files.")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    output = args.output.expanduser().resolve()
    # Process explicit assignments first if a parent also appears in folders.
    inputs = (
        [(p, "hex_lattice") for p in args.hex_folders]
        + [(p, "sobol") for p in args.sobol_folders]
        + [(p, None) for p in args.folders]
    )
    if not inputs:
        parser.error("Supply input folders, --hex-folders, and/or --sobol-folders.")
    inputs = [(p.expanduser().resolve(), method) for p, method in inputs]
    for root, _ in inputs:
        if not root.is_dir():
            parser.error(f"Input folder does not exist: {root}")
        if root == output or output in root.parents:
            parser.error(f"Input folder must not be inside the output folder: {root}")
    try:
        jobs, ignored, errors = make_plan(inputs, output)
    except ValueError as exc:
        parser.error(str(exc))

    pending, skipped = [], 0
    for source, destination in jobs:
        if destination.exists() and not args.overwrite:
            print(f"SKIP existing output: {destination}")
            skipped += 1
        else:
            pending.append((source, destination))
    if args.dry_run:
        for source, destination in pending:
            print(f"WOULD CONVERT {source}\n           -> {destination}")
        print(f"Dry run: {len(pending)} planned, {skipped} existing, {ignored} non-spectra, {errors} errors.")
        return 1 if errors or not jobs else 0
    if not pending:
        print(f"Nothing to convert: {skipped} existing outputs, {ignored} non-spectra CSVs, {errors} errors.")
        return 1 if errors or not jobs else 0

    try:
        converter = load_converter(args.converter.expanduser().resolve())
        cmf = args.cmf_file or getattr(converter, "DEFAULT_CIE_JUDD_CMF", None)
        if cmf is None:
            raise ValueError("Supply --cmf-file /path/to/ciexyz31.txt.")
        cmf = Path(cmf).expanduser().resolve()
        if not cmf.is_file():
            raise ValueError(f"CMF file not found: {cmf}. Supply --cmf-file /path/to/ciexyz31.txt.")
        # Validate shared configuration once before attempting every input.
        converter._load_cmf(cmf=args.cmf, cmf_file=cmf)
        for method in METHODS:
            (output / method).mkdir(parents=True, exist_ok=True)
    except Exception as exc:
        parser.error(f"Cannot initialize conversion: {exc}")

    converted = 0
    for source, destination in pending:
        temporary = None
        try:
            destination.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                dir=destination.parent, prefix=f".{destination.stem}_", suffix=".csv", delete=False
            ) as handle:
                temporary = Path(handle.name)
            converter.convert_spd_csv_to_xyz(
                input_file=source, output_file=temporary, cmf=args.cmf, cmf_file=cmf
            )
            # Failed conversions cannot replace a previously successful file.
            os.replace(temporary, destination)
            converted += 1
            print(f"OK {source}\n-> {destination}")
        except Exception as exc:
            errors += 1
            print(f"ERROR converting {source}: {exc}", file=sys.stderr)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    print(f"Done: {converted} converted, {skipped} existing, {ignored} non-spectra, {errors} errors.")
    print(f"Output folder: {output}")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
