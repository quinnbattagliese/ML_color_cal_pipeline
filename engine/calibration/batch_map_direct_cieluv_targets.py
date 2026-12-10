#!/usr/bin/env python3
"""Run the existing CIELUV mapper for every hex_lattice_N / sobol_N model.

Place this file beside map_direct_cieluv_targets.py (the downloaded filename
map_direct_cieluv_targets(1).py is also recognized) and the model class modules.
The updated mapper and its dependencies are required; this wrapper uses only
the Python standard library and runs models sequentially.

Example without a measurement CSV (replace Xn Yn Zn with actual reference XYZ):
    python batch_map_direct_cieluv_targets.py --targets-luv-path targets.csv \
        --reference-white-xyz Xn Yn Zn

Alternatively, use a white from one shared measurement CSV:
    python batch_map_direct_cieluv_targets.py --targets-luv-path targets.csv \
        --measured-xyz-path measurements.csv --use-measured-white

Or look up each model's white using data/run_config.json:
    python batch_map_direct_cieluv_targets.py --targets-luv-path targets.csv \
        --use-model-config-white
This reads white_id and input_files from each config, then obtains the XYZ of
that patch from the listed CSV files (id,X,Y,Z columns required). Multiple
measurements of the same white patch are averaged. Configs contain patch IDs
and source paths, not necessarily white XYZ values. Source CSVs must still exist;
relative paths are resolved beside the mapper script, normally the project root.
Different model whites can give different XYZ targets for the same LUV values.

For targets defined using an original reference white, replace
--use-measured-white with --reference-white-xyz Xn Yn Zn using the actual values
and the XYZ units expected by the models. The same reference is passed to all
models. No chromatic adaptation or luminance rescaling is performed.

Expected layout under --models-root (default: ./outputs/02_fit_screen_model
relative to this script):
    hex_lattice_256/data/screen_xyz_to_rgb_mlp_model.pth
    sobol_256/data/screen_xyz_to_rgb_mlp_model.pth

No measurement CSV is required with --reference-white-xyz. If one is explicitly
supplied, it is included only as optional measurement metadata.
With --use-measured-white and no --measured-xyz-path, each model's
data/combined_measured_xyz_clean.csv is tried first, then
--models-root/data/combined_measured_xyz_clean.csv.
With --use-measured-white, different measurement files can give different XYZ
targets. Use a shared measurement CSV or a fixed original reference when the
models should receive exactly the same requested XYZ values.

Output under a new timestamped run directory by default:
    rgb/hex_lattice_256_rgb.tsv          Accepted id,r,g,b for this model
    rgb/sobol_256_rgb.tsv               Accepted id,r,g,b for this model
    models/<model_name>/data/           All original mapper output files
    models/<model_name>/mapper.log      Captured stdout and stderr
    batch_summary.csv                  Success/failure, counts, file paths

RGB files contain only targets accepted by the original mapper. Rejected
targets remain in the detailed/flagged reports. IDs can differ across models;
compare using IDs, not row positions. Nothing is clipped into the RGB export.
--validate-roundtrip enables the per-model RGB->XYZ model. Setting
--max-delta-e-luv also enables validation and enforces that export tolerance.

--output-root sets the exact run directory; it must not already exist, to avoid
mixing runs or overwriting results. Default runs have unique timestamped names.
Exit codes: 0 = every model succeeded; 1 = one or more failed; 2 = setup error.
A successful model can still export zero targets (a header-only RGB TSV).
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys


BASE = Path(__file__).resolve().parent
MODEL_FOLDER = re.compile(r"^(hex_lattice|sobol)_(\d+)$")
MEASUREMENTS = "combined_measured_xyz_clean.csv"
SUMMARY_FIELDS = [
    "model", "sampling", "num_samples", "status", "n_targets", "n_exported",
    "n_predicted_in_gamut", "n_predicted_out_of_gamut", "rgb_file",
    "model_file", "measured_xyz_file", "details_dir", "log_file", "error",
    "reference_source", "reference_X", "reference_Y", "reference_Z", "reference_config_file",
]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--targets-luv-path", required=True, type=Path)
    parser.add_argument("--models-root", type=Path,
                        default=BASE / "outputs" / "02_fit_screen_model")
    parser.add_argument("--mapper-script", type=Path,
                        help="Path to the original single-model mapper.")
    parser.add_argument("--model-filename", default="screen_xyz_to_rgb_mlp_model.pth")
    parser.add_argument("--roundtrip-model-filename", default="screen_rgb_to_xyz_mlp_model.pth")
    parser.add_argument("--measured-xyz-path", type=Path,
                        help="Optional shared measurement CSV; needed only to obtain a measured white.")
    parser.add_argument("--white-id", default="1")
    white = parser.add_mutually_exclusive_group(required=True)
    white.add_argument("--reference-white-xyz", nargs=3, type=float, metavar=("Xn", "Yn", "Zn"))
    white.add_argument("--use-measured-white", action="store_true")
    white.add_argument("--use-model-config-white", action="store_true",
                       help="Read each model's data/run_config.json and look up its white in input_files.")
    parser.add_argument("--validate-roundtrip", action="store_true")
    parser.add_argument("--max-delta-e-luv", type=float)
    parser.add_argument("--output-root", type=Path,
                        help="Exact new output directory; must not already exist.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.use_model_config_white and args.measured_xyz_path is not None:
        parser.error("--use-model-config-white reads measurement paths from each config; "
                     "do not also pass --measured-xyz-path.")
    if args.max_delta_e_luv is not None:
        if not math.isfinite(args.max_delta_e_luv) or args.max_delta_e_luv < 0:
            parser.error("--max-delta-e-luv must be finite and nonnegative.")
    if args.reference_white_xyz is not None:
        x, y, z = args.reference_white_xyz
        if (not all(math.isfinite(v) and v >= 0 for v in (x, y, z))
                or y <= 0 or not math.isfinite(x + 15 * y + 3 * z)):
            parser.error("Reference white must be finite, nonnegative XYZ with Y > 0.")
    for name in (args.model_filename, args.roundtrip_model_filename):
        if not name or Path(name).name != name or name in (".", ".."):
            parser.error("Model filenames must be simple filenames inside each data folder.")
    targets = args.targets_luv_path.resolve()
    if not targets.is_file():
        parser.error(f"Target CSV not found: {targets}")
    models_root = args.models_root.resolve()
    if not models_root.is_dir():
        parser.error(f"Models directory not found: {models_root}")
    if args.mapper_script is None:
        candidates = [BASE / "map_direct_cieluv_targets.py",
                      BASE / "map_direct_cieluv_targets(1).py"]
        mapper = next((p for p in candidates if p.is_file()), None)
        if mapper is None:
            parser.error("Place the original mapper beside this file or pass --mapper-script.")
    else:
        mapper = args.mapper_script.resolve()
        if not mapper.is_file():
            parser.error(f"Mapper script not found: {mapper}")
    shared_measured = args.measured_xyz_path.resolve() if args.measured_xyz_path else None
    if shared_measured is not None and not shared_measured.is_file():
        parser.error(f"Shared measurement CSV not found: {shared_measured}")
    model_dirs = [p for p in models_root.iterdir() if p.is_dir() and MODEL_FOLDER.fullmatch(p.name)]
    model_dirs.sort(key=lambda p: (MODEL_FOLDER.fullmatch(p.name).group(1),
                                  int(MODEL_FOLDER.fullmatch(p.name).group(2)), p.name))
    if not model_dirs:
        parser.error(f"No hex_lattice_<number> or sobol_<number> directories in {models_root}")
    stamp = datetime.now(timezone.utc).strftime("run_%Y%m%dT%H%M%S_%fZ")
    output_root = (args.output_root or BASE / "outputs" / "03_map_direct_cieluv_targets_batch" / stamp).resolve()
    try:
        output_root.mkdir(parents=True, exist_ok=False)
    except OSError as exc:
        parser.error(f"Cannot create a fresh output directory: {exc}")
    (output_root / "rgb").mkdir()
    validate = args.validate_roundtrip or args.max_delta_e_luv is not None
    failed = 0
    summary_path = output_root / "batch_summary.csv"
    print(f"Found {len(model_dirs)} model folders. Output: {output_root}", flush=True)
    with summary_path.open("w", newline="", encoding="utf-8") as summary_file:
        writer = csv.DictWriter(summary_file, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        for index, folder in enumerate(model_dirs, start=1):
            family, sample_count = MODEL_FOLDER.fullmatch(folder.name).groups()
            data = folder / "data"
            model_path = data / args.model_filename
            config_path = data / "run_config.json"
            measured = shared_measured
            if measured is None and args.use_measured_white:
                choices = [data / MEASUREMENTS, models_root / "data" / MEASUREMENTS]
                measured = next((p for p in choices if p.is_file()), choices[0])
            model_output = output_root / "models" / folder.name
            model_output.mkdir(parents=True)
            log_path = model_output / "mapper.log"
            row = dict.fromkeys(SUMMARY_FIELDS, "")
            row.update(model=folder.name, sampling=family, num_samples=sample_count,
                       status="failed", model_file=str(model_path),
                       measured_xyz_file=str(measured) if measured is not None else "",
                       details_dir=str(model_output / "data"),
                       log_file=str(log_path))
            print(f"[{index}/{len(model_dirs)}] {folder.name}", flush=True)
            try:
                required = [model_path]
                if args.use_model_config_white:
                    required.append(config_path)
                if measured is not None:
                    required.append(measured)
                if validate:
                    required.append(data / args.roundtrip_model_filename)
                missing = [str(p) for p in required if not p.is_file()]
                if missing:
                    raise FileNotFoundError("Missing required file(s): " + "; ".join(missing))
                command = [sys.executable, str(mapper), "--targets-luv-path", str(targets),
                           "--xyz-to-rgb-model-path", str(model_path),
                           "--white-id", args.white_id,
                           "--output-root", str(model_output)]
                if measured is not None:
                    command += ["--measured-xyz-path", str(measured)]
                if args.use_model_config_white:
                    command += ["--reference-config-path", str(config_path)]
                elif args.use_measured_white:
                    command.append("--use-measured-white")
                else:
                    command += ["--reference-white-xyz", *map(str, args.reference_white_xyz)]
                if validate:
                    command += ["--rgb-to-xyz-model-path", str(data / args.roundtrip_model_filename)]
                if args.max_delta_e_luv is not None:
                    command += ["--max-delta-e-luv", str(args.max_delta_e_luv)]
                with log_path.open("w", encoding="utf-8") as log:
                    result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False)
                if result.returncode != 0:
                    raise RuntimeError(f"Mapper exited with code {result.returncode}; see {log_path}")
                run_summary = json.loads((model_output / "data" / "run_summary.json").read_text(encoding="utf-8"))
                for field in ("n_targets", "n_exported", "n_predicted_in_gamut", "n_predicted_out_of_gamut"):
                    row[field] = run_summary[field]
                row["reference_source"] = run_summary["reference_source"]
                for channel, value in zip("XYZ", run_summary["reference_white_xyz"]):
                    row[f"reference_{channel}"] = value
                row["reference_config_file"] = run_summary.get("reference_config_path") or ""
                row["measured_xyz_file"] = "; ".join(run_summary.get("measurement_source_paths", []))
                rgb_file = output_root / "rgb" / f"{folder.name}_rgb.tsv"
                shutil.copyfile(model_output / "data" / "new_screen_colors_rgb_in_gamut.tsv", rgb_file)
                row.update(status="ok", rgb_file=str(rgb_file))
                print(f"  Exported {row['n_exported']}/{row['n_targets']} targets: {rgb_file.name}", flush=True)
            except Exception as exc:
                failed += 1
                row["error"] = f"{type(exc).__name__}: {exc}"
                with log_path.open("a", encoding="utf-8") as log:
                    log.write("\nBatch runner: " + row["error"] + "\n")
                print(f"  FAILED: {row['error']}", file=sys.stderr, flush=True)
            writer.writerow(row)
            summary_file.flush()
    print(f"Finished: {len(model_dirs) - failed} succeeded, {failed} failed. Summary: {summary_path}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
