#!/usr/bin/env python3
"""Create one target-vs-measured LUV results CSV for every measured file.

Target and measured files are paired by filename when either folder has more
than one file. A single target file is treated as a shared target table for all
measured files. Rows are joined by ID, never by row position.

R, G, and B may be present in either LUV file. If they are stored separately,
pass the corresponding RGB folder with --rgb-folder. The target input may be
either a CSV/TSV file or a folder. Detailed target files with id,
target_L, target_u, and target_v columns are supported; input_L/input_u/input_v
are ignored.

Example:
    python error_functions_rgb_join.py \
        --target-folder ./hex_lattice_target_LUV \
        --measured-folder ./hex_lattice_measured_LUV \
        --output-folder ./hex_lattice_error_results

If RGB values are in a separate folder:
    python error_functions_rgb_join.py \
        --target-folder ./target_LUV \
        --measured-folder ./hex_lattice_measured_LUV \
        --rgb-folder ./hex_lattice_rgb \
        --output-folder ./hex_lattice_error_results

Input LUV files need an ID column and L, U, V columns (accepted variants
include ID/target_id, L/L*, U/u*, V/v*, target_L, and measured_L). Output
columns are ID,R,G,B,target_L,target_U,target_V,measured_L,measured_U,
Measured_V,res_L,res_U,res_V,sp_color_diff. Residuals are target minus measured;
sp_color_diff is the Euclidean distance in CIELUV (Delta E*uv).
"""

import argparse
import math
import re
from pathlib import Path

import pandas as pd


OUTPUT_COLUMNS = [
    "ID", "R", "G", "B",
    "target_L", "target_U", "target_V",
    "measured_L", "measured_U", "Measured_V",
    "res_L", "res_U", "res_V", "sp_color_diff",
]


def per_channel_residuals(target_luv, measured_luv):
    """Return target-minus-measured residuals for L, U, and V."""
    return tuple(float(target) - float(measured) for target, measured in zip(target_luv, measured_luv))


def single_point_color_difference(target_luv, measured_luv):
    """Return Euclidean CIELUV color difference (Delta E*uv)."""
    return math.sqrt(sum((float(target) - float(measured)) ** 2
                         for target, measured in zip(target_luv, measured_luv)))


def _read_table(path):
    sep = "\t" if path.suffix.lower() in {".tsv", ".tab"} else ","
    df = pd.read_csv(path, sep=sep, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    df.columns = [str(column).strip() for column in df.columns]
    return df


def _norm(column):
    return re.sub(r"[^a-z0-9]", "", str(column).lower())


def _find_column(df, aliases, label, required=True):
    normalized = {}
    for column in df.columns:
        normalized.setdefault(_norm(column), []).append(column)
    for alias in aliases:
        matches = normalized.get(_norm(alias), [])
        if len(matches) > 1:
            raise ValueError(f"{label}: multiple columns match {alias!r}: {matches}")
        if matches:
            return matches[0]
    if required:
        raise ValueError(f"{label}: missing a required column; accepted names: {aliases}")
    return None


def _numeric(series, label):
    values = pd.to_numeric(series, errors="coerce")
    if values.isna().any():
        raise ValueError(f"{label} contains missing or nonnumeric values")
    return values


def _read_id_luv(path, role):
    raw = _read_table(path)
    id_column = _find_column(raw, ["target_id", "measured_id", "id"], f"{path} ID")
    aliases = {
        "L": (["target_L", "measured_L", "L", "L*"], f"{role} L"),
        "U": (["target_U", "target_u", "measured_U", "measured_u", "U", "u", "u*"], f"{role} U"),
        "V": (["target_V", "target_v", "measured_V", "measured_v", "V", "v", "v*"], f"{role} V"),
    }
    ids = _numeric(raw[id_column], f"{path} ID")
    if not ids.mod(1).eq(0).all():
        raise ValueError(f"{path} ID values must be integers")
    result = pd.DataFrame({"ID": ids.astype("int64")})
    if result["ID"].duplicated().any():
        raise ValueError(f"{path} contains duplicate IDs")
    prefix = "target" if role == "target" else "measured"
    for channel, (candidates, label) in aliases.items():
        column = _find_column(raw, candidates, f"{path} {label}")
        result[f"{prefix}_{channel}"] = _numeric(raw[column], f"{path} {label}")

    rgb_aliases = {
        "R": ["target_R", "measured_R", "R", "r"],
        "G": ["target_G", "measured_G", "G", "g"],
        "B": ["target_B", "measured_B", "B", "b"],
    }
    found = {channel: _find_column(raw, names, f"{path} {channel}", required=False)
             for channel, names in rgb_aliases.items()}
    present = [column is not None for column in found.values()]
    if any(present) and not all(present):
        raise ValueError(f"{path} must provide all three RGB columns R, G, and B, or none")
    if all(present):
        for channel, column in found.items():
            values = _numeric(raw[column], f"{path} {channel}")
            if not values.between(0, 255).all() or not values.mod(1).eq(0).all():
                raise ValueError(f"{path} {channel} values must be integers from 0 to 255")
            result[f"{role}_{channel}"] = values.astype("int64")
    return result


def _read_rgb(path):
    raw = _read_table(path)
    id_column = _find_column(raw, ["target_id", "measured_id", "id"], f"{path} ID")
    ids = _numeric(raw[id_column], f"{path} ID")
    if not ids.mod(1).eq(0).all():
        raise ValueError(f"{path} ID values must be integers")
    result = pd.DataFrame({"ID": ids.astype("int64")})
    if result["ID"].duplicated().any():
        raise ValueError(f"{path} contains duplicate IDs")
    for channel in ("R", "G", "B"):
        column = _find_column(raw, [channel, channel.lower()], f"{path} {channel}")
        values = _numeric(raw[column], f"{path} {channel}")
        if not values.between(0, 255).all() or not values.mod(1).eq(0).all():
            raise ValueError(f"{path} {channel} values must be integers from 0 to 255")
        result[channel] = values.astype("int64")
    return result


def _files_in(folder):
    return sorted(path for path in folder.rglob("*")
                  if path.is_file() and path.suffix.lower() in {".csv", ".tsv", ".tab"})


def _pair_key(path, root):
    stem = str(path.relative_to(root).with_suffix("")).lower()
    for token in (
        "_with_target_id", "_with_id", "_target_luv", "_measured_luv",
        "_target", "_targets", "_measured", "_measurements", "_measurement",
        "_recorded_spectra", "_xyz_averaged", "_averaged_xyz", "_luv", "_rgb", "_xyz",
    ):
        stem = stem.replace(token, "")
    return re.sub(r"[^a-z0-9]+", "_", stem).strip("_")


def _index_files(files, root, label):
    result = {}
    for path in files:
        key = _pair_key(path, root)
        if key in result:
            raise ValueError(f"Ambiguous {label} files map to key {key!r}: {result[key]} and {path}")
        result[key] = path
    return result


def _match_file(path, root, file_map, label):
    if len(file_map) == 1:
        return next(iter(file_map.values()))
    key = _pair_key(path, root)
    if key not in file_map:
        raise ValueError(f"No {label} file matches {path.name} (pairing key {key!r})")
    return file_map[key]


def _select_rgb(comparison, rgb_table, source_label):
    if rgb_table is not None:
        comparison = comparison.merge(rgb_table, on="ID", how="left", validate="one_to_one", sort=False)
        if comparison[["R", "G", "B"]].isna().any().any():
            missing = comparison.loc[comparison["R"].isna(), "ID"].tolist()
            raise ValueError(f"RGB file {source_label} is missing IDs: {missing[:20]}")

    sources = [name for name in ("target", "measured")
               if all(f"{name}_{channel}" in comparison for channel in ("R", "G", "B"))]
    for name in sources:
        for channel in ("R", "G", "B"):
            column = f"{name}_{channel}"
            if comparison[column].isna().any():
                raise ValueError(f"{name} RGB data has missing values")
    if not sources and rgb_table is None:
        raise ValueError(
            "R, G, and B are not present in either LUV file; pass the matching files with --rgb-folder"
        )
    if len(sources) == 2:
        for channel in ("R", "G", "B"):
            if not comparison[f"target_{channel}"].astype("int64").equals(
                comparison[f"measured_{channel}"].astype("int64")
            ):
                raise ValueError(f"Target and measured RGB values disagree for channel {channel}")

    for channel in ("R", "G", "B"):
        if sources:
            chosen = comparison[f"target_{channel}"] if "target" in sources else comparison[f"measured_{channel}"]
            if channel in comparison and not chosen.astype("int64").equals(comparison[channel].astype("int64")):
                raise ValueError(f"RGB folder and inline RGB values disagree for channel {channel}")
            comparison[channel] = chosen.astype("int64")
        elif channel not in comparison:
            raise ValueError("RGB table is incomplete")
    return comparison


def compute_errors_from_files(target_path, measured_path, output_path, rgb_path=None):
    """Compare one pair of LUV files by ID and write its results CSV."""
    target = _read_id_luv(target_path, "target")
    measured = _read_id_luv(measured_path, "measured")
    comparison = measured.merge(target, on="ID", how="left", validate="one_to_one", sort=False)
    missing_targets = comparison["target_L"].isna()
    if missing_targets.any():
        ids = comparison.loc[missing_targets, "ID"].tolist()
        raise ValueError(f"Target file {target_path} is missing measured IDs: {ids[:20]}")

    rgb_table = _read_rgb(rgb_path) if rgb_path is not None else None
    comparison = _select_rgb(comparison, rgb_table, rgb_path)

    comparison["res_L"] = comparison["target_L"] - comparison["measured_L"]
    comparison["res_U"] = comparison["target_U"] - comparison["measured_U"]
    comparison["res_V"] = comparison["target_V"] - comparison["measured_V"]
    comparison["Measured_V"] = comparison["measured_V"]
    comparison["sp_color_diff"] = comparison.apply(
        lambda row: single_point_color_difference(
            (row["target_L"], row["target_U"], row["target_V"]),
            (row["measured_L"], row["measured_U"], row["measured_V"]),
        ), axis=1,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    comparison[OUTPUT_COLUMNS].to_csv(output_path, index=False)
    absent = len(set(target["ID"]) - set(measured["ID"]))
    print(f"Wrote {output_path}: {len(comparison)} matched IDs; {absent} target IDs without measurements")
    return comparison


def process_folders(target_folder, measured_folder, output_folder, rgb_folder=None):
    target_folder = target_folder.expanduser().resolve()
    measured_folder = measured_folder.expanduser().resolve()
    output_folder = output_folder.expanduser().resolve()
    rgb_folder = rgb_folder.expanduser().resolve() if rgb_folder else None
    def input_files(path, label):
        if path.is_file():
            return [path], path.parent
        if path.is_dir():
            return _files_in(path), path
        raise ValueError(f"{label} file or folder does not exist: {path}")

    targets, target_root = input_files(target_folder, "Target")
    measured_files, measured_root = input_files(measured_folder, "Measured")
    if output_folder == target_root or output_folder in target_root.parents:
        raise ValueError("Output folder must not contain the target input folder")
    if measured_folder.is_dir() and (
        output_folder == measured_folder or output_folder in measured_folder.parents
    ):
        raise ValueError("Output folder must not contain the measured input folder")
    if rgb_folder is not None:
        rgb_files, rgb_root = input_files(rgb_folder, "RGB")
    else:
        rgb_files, rgb_root = [], None
    if not targets:
        raise ValueError(f"No CSV/TSV target files found in {target_root}")
    if not measured_files:
        raise ValueError(f"No CSV/TSV measured files found in {measured_root}")
    target_map = _index_files(targets, target_root, "target") if len(targets) > 1 else {"__single__": targets[0]}
    rgb_map = _index_files(rgb_files, rgb_root, "RGB") if len(rgb_files) > 1 else ({"__single__": rgb_files[0]} if rgb_files else {})

    written = 0
    for measured_path in measured_files:
        target_path = _match_file(measured_path, measured_root, target_map, "target")
        rgb_path = _match_file(measured_path, measured_root, rgb_map, "RGB") if rgb_map else None
        relative = measured_path.relative_to(measured_root) if measured_root.is_dir() else Path(measured_path.name)
        output_path = output_folder / relative.parent / f"{measured_path.stem}_error_results.csv"
        compute_errors_from_files(target_path, measured_path, output_path, rgb_path)
        written += 1
    return written


def build_parser():
    parser = argparse.ArgumentParser(description="Batch-compare target and measured LUV files by ID.")
    parser.add_argument("--target-folder", "--target-file", "--targets", required=True, type=Path,
                        help="Target LUV CSV/TSV file or folder with one shared file or matching per-file targets")
    parser.add_argument("--measured-folder", "--measured", required=True, type=Path,
                        help="Folder containing measured LUV CSV/TSV files")
    parser.add_argument("--rgb-folder", type=Path, default=None,
                        help="Optional folder with matching ID,R,G,B CSV/TSV files, if RGB is not in the LUV files")
    parser.add_argument("--output-folder", "--output-dir", required=True, type=Path,
                        help="Folder for one results CSV per measured file")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        count = process_folders(args.target_folder, args.measured_folder,
                                args.output_folder, args.rgb_folder)
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        raise SystemExit(f"Error: {exc}") from None
    print(f"Done: wrote {count} results files.")


if __name__ == "__main__":
    main()
