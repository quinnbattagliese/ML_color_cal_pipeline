#!/usr/bin/env python3
"""Map complete CIE L*u*v* coordinates to a calibrated monitor, without a gray.

Put this file beside xyz_to_rgb_mlp.py and (optionally) rgb_to_xyz_mlp.py.
It uses the load_state/predict_rgb/predict_xyz interfaces in your original script.
Dependencies: numpy, pandas, and the dependencies required by your model classes.

Input CSV (illustrative values, not measured targets):
    id,description,L,u,v
    1,target_A,60,20,10
    2,target_B,70,-15,25

Choose the reference explicitly:
  --reference-white-xyz Xn Yn Zn
      Use the ORIGINAL reference that defined your supplied LUV coordinates.
      Express it in the same XYZ units/scale as the new monitor model. For
      absolute matching, retain the original reference luminance as well as
      chromaticity. No chromatic adaptation or luminance rescaling is applied.
      No measurement CSV is needed in this mode. An explicitly supplied
      --measured-xyz-path is read only for optional measurement metadata.
  --use-measured-white
      Use the mean XYZ for --white-id in the measured CSV, as in the original
      script. Choose this only when you intend to interpret your LUV numbers
      relative to that measured white. This can change old targets' XYZ.
  --reference-config-path path/to/run_config.json
      Obtain white_id and input_files from a model's training config. Read
      those CSV files and average the valid XYZ measurements for that white ID.
      Relative input paths are resolved beside this script (the project root).
      Source CSVs must still exist and contain id,X,Y,Z. This also interprets
      the LUV targets relative to that model's measured white.

Example, using the new measured white and default calibration paths:
    python map_direct_cieluv_targets.py --targets-luv-path targets.csv \
        --use-measured-white

To preserve old target XYZ, replace --use-measured-white with
--reference-white-xyz followed by the three original reference values.

Optional forward validation:
    --rgb-to-xyz-model-path outputs/02_fit_screen_model/data/screen_rgb_to_xyz_mlp_model.pth
    --max-delta-e-luv 2
The latter is a user-chosen export tolerance, NOT a universal gamut threshold.
It requires the RGB->XYZ model and is applied to the rounded 8-bit RGB prediction.

Outputs under outputs/03_map_direct_cieluv_targets/data/:
  target_colors_detailed.csv          All targets, raw RGB, flags, validation.
  flagged_targets.csv                Targets excluded from the RGB export.
  all_target_xyz.tsv                  All requested XYZ, with validity flags.
  new_screen_colors_rgb_in_gamut.tsv  Exportable id,r,g,b only, no background row.
  new_screen_colors_xyz_in_gamut.tsv  Matching requested XYZ, same IDs and order.
  run_summary.json                    Reference, paths, counts and limitations.

Gamut is an MLP ESTIMATE: a finite, nonnegative target XYZ whose UNCLIPPED
predicted RGB lies in [0,255] passes the range check. In-range inverse-network
output does not prove reachability; out-of-range output can also reflect model
error. No bounded optimization or physical gamut proof is performed. Optional
RGB->XYZ validation reports model-predicted, not measured, reproduction error.
Use measured patches to confirm critical targets. Invalid inputs/model failures
are distinct from predicted out-of-gamut targets. Failed targets are never clipped
into the RGB export. L* > 100 is allowed (an original white can be dimmer than the
new display); L* = 0 requires u* = v* = 0.

When used, the measured CSV must contain id,X,Y,Z; r,g,b and rep are optional. If RGB columns
are present, their values must be valid 8-bit codes. The model and measurement
XYZ units, observer, monitor settings, and rendering pipeline must agree. Black
offsets and response curves are assumed to be represented by the fitted models;
this script does not apply another gamma or black-level correction.

Conversion reference (independent of any Python colour package):
https://colour.readthedocs.io/en/develop/_modules/colour/models/cie_luv.html
"""

from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


BASE = Path(__file__).resolve().parent
CALIBRATION_DATA = BASE / "outputs" / "02_fit_screen_model" / "data"
DEFAULT_OUTPUT = BASE / "outputs" / "03_map_direct_cieluv_targets"
KAPPA = 24389.0 / 27.0
EPSILON = 216.0 / 24389.0


def validate_reference(reference_xyz: np.ndarray) -> np.ndarray:
    ref = np.asarray(reference_xyz, dtype=float)
    if ref.shape != (3,) or not np.isfinite(ref).all():
        raise ValueError("Reference white must contain three finite XYZ values.")
    if np.any(ref < 0) or ref[1] <= 0:
        raise ValueError("Reference XYZ must be nonnegative, with Y > 0.")
    if not np.isfinite(ref[0] + 15 * ref[1] + 3 * ref[2]):
        raise ValueError("Reference XYZ is too large for conversion.")
    return ref


def xyz_to_cie_luv(xyz_values: np.ndarray, reference_xyz: np.ndarray) -> np.ndarray:
    xyz = np.asarray(xyz_values, dtype=float)
    ref = validate_reference(reference_xyz)
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError("xyz_values must be an Nx3 array.")
    if not np.isfinite(xyz).all() or np.any(xyz < 0):
        raise ValueError("XYZ values must be finite and nonnegative.")
    den_ref = ref[0] + 15 * ref[1] + 3 * ref[2]
    un, vn = 4 * ref[0] / den_ref, 9 * ref[1] / den_ref
    X, Y, Z = xyz.T
    den = X + 15 * Y + 3 * Z
    up = np.divide(4 * X, den, out=np.zeros_like(X), where=den > 0)
    vp = np.divide(9 * Y, den, out=np.zeros_like(Y), where=den > 0)
    yr = Y / ref[1]
    L = np.where(yr > EPSILON, 116 * np.cbrt(yr) - 16, KAPPA * yr)
    return np.column_stack((L, 13 * L * (up - un), 13 * L * (vp - vn)))


def cie_luv_to_xyz(luv_values: np.ndarray, reference_xyz: np.ndarray) -> np.ndarray:
    """Convert without substituting sentinel XYZ values for invalid LUV."""
    luv = np.asarray(luv_values, dtype=float)
    ref = validate_reference(reference_xyz)
    if luv.ndim != 2 or luv.shape[1] != 3:
        raise ValueError("luv_values must be an Nx3 array.")
    if not np.isfinite(luv).all():
        raise ValueError("LUV values must be finite numbers.")
    L, u, v = luv.T
    if np.any(L < 0):
        raise ValueError("L* cannot be negative.")
    black = L == 0
    if np.any(black & ((u != 0) | (v != 0))):
        raise ValueError("At L*=0, both u* and v* must be zero.")
    den_ref = ref[0] + 15 * ref[1] + 3 * ref[2]
    un, vn = 4 * ref[0] / den_ref, 9 * ref[1] / den_ref
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        up = np.divide(u, 13 * L, out=np.zeros_like(u), where=~black) + un
        vp = np.divide(v, 13 * L, out=np.zeros_like(v), where=~black) + vn
        if np.any((~black) & (vp <= 0)):
            raise ValueError("LUV implies nonpositive v-prime at positive L*.")
        Y = ref[1] * np.where(L > 8, ((L + 16) / 116) ** 3, L / KAPPA)
        X = 9 * Y * up / (4 * vp)
        Z = Y * (12 - 3 * up - 20 * vp) / (4 * vp)
    xyz = np.column_stack((X, Y, Z))
    xyz[black] = 0
    if not np.isfinite(xyz).all():
        raise ValueError("LUV conversion produced nonfinite XYZ.")
    # Only absorb floating-point cancellation at an exact zero boundary.
    tolerance = 1e-12 * max(float(np.max(ref)), 1.0)
    if np.any(xyz < -tolerance):
        raise ValueError("LUV implies negative XYZ; check coordinates and reference white.")
    return np.maximum(xyz, 0)


def column_lookup(df: pd.DataFrame) -> dict[str, str]:
    lookup: dict[str, str] = {}
    for column in df.columns:
        key = str(column).strip().lower()
        if key in lookup:
            raise ValueError(f"Ambiguous duplicate column: {column!r}")
        lookup[key] = column
    return lookup


def resolve_column(lookup: dict[str, str], candidates: list[str]) -> str:
    matches = list(dict.fromkeys(lookup[x.lower()] for x in candidates if x.lower() in lookup))
    if len(matches) != 1:
        raise ValueError(f"Expected one of {candidates}; found {matches}.")
    return matches[0]


def load_targets(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    lookup = column_lookup(df)
    if df.empty:
        raise ValueError("Target CSV contains no targets.")
    try:
        columns = [resolve_column(lookup, names) for names in (
            ["L", "L*", "L_star", "target_L"],
            ["u", "u*", "u_star", "target_u"],
            ["v", "v*", "v_star", "target_v"],
        )]
    except ValueError as exc:
        raise ValueError("Targets require complete L,u,v coordinates, not delta_L/U/V. " + str(exc)) from exc
    out = pd.DataFrame(index=df.index)
    out["id"] = (df[lookup["id"]].str.strip() if "id" in lookup
                 else pd.Series([str(i + 1) for i in range(len(df))], index=df.index))
    if out["id"].eq("").any() or out["id"].duplicated().any():
        raise ValueError("Target IDs must be nonempty and unique.")
    out["source_row"] = np.arange(len(df)) + 2
    description = next((lookup[x] for x in ["description", "label", "name"] if x in lookup), None)
    out["description"] = df[description] if description is not None else ""
    for name, source in zip(["L", "u", "v"], columns):
        out[f"input_{name}"] = df[source]
        out[f"target_{name}"] = pd.to_numeric(df[source], errors="coerce")
    return out


def load_measured_xyz(path: Path) -> tuple[pd.DataFrame, int]:
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    lookup = column_lookup(df)
    required = ["id", "x", "y", "z"]
    missing = [name for name in required if name not in lookup]
    if missing:
        raise ValueError(f"Measured CSV is missing columns: {missing}")
    rgb_present = [name in lookup for name in ["r", "g", "b"]]
    if any(rgb_present) and not all(rgb_present):
        raise ValueError("Measured CSV must contain all three RGB columns or none.")
    out = pd.DataFrame({"id": df[lookup["id"]].str.strip()})
    for name in ["X", "Y", "Z"]:
        out[name] = pd.to_numeric(df[lookup[name.lower()]], errors="coerce")
    valid = np.isfinite(out[["X", "Y", "Z"]]).all(axis=1)
    valid &= (out[["X", "Y", "Z"]] >= 0).all(axis=1)
    valid &= out["id"].ne("")
    if all(rgb_present):
        for name in ["r", "g", "b"]:
            out[name] = pd.to_numeric(df[lookup[name]], errors="coerce")
        valid &= np.isfinite(out[["r", "g", "b"]]).all(axis=1)
        valid &= ((out[["r", "g", "b"]] >= 0) & (out[["r", "g", "b"]] <= 255)).all(axis=1)
    excluded = int((~valid).sum())
    out = out.loc[valid].reset_index(drop=True)
    if out.empty:
        raise ValueError("Measured CSV has no valid measurements.")
    return out, excluded


def measured_white(df: pd.DataFrame, white_id: str, *, required: bool) -> tuple[np.ndarray | None, int]:
    selected = df["id"].eq(str(white_id))
    try:
        number = float(white_id)
        selected |= pd.to_numeric(df["id"], errors="coerce").eq(number)
    except ValueError:
        pass
    rows = df.loc[selected]
    if rows.empty:
        if required:
            raise ValueError(f"No valid measurements for white ID {white_id!r}.")
        return None, 0
    if all(name in rows for name in ["r", "g", "b"]):
        if len(rows[["r", "g", "b"]].drop_duplicates()) != 1:
            raise ValueError("White ID corresponds to multiple RGB settings; do not average different patches.")
    white = validate_reference(rows[["X", "Y", "Z"]].mean().to_numpy(dtype=float))
    return white, len(rows)


def load_model(module_name: str, class_name: str, path: Path) -> Any:
    if not path.is_file():
        raise FileNotFoundError(f"Model file not found: {path}")
    if __package__:
        module = importlib.import_module(f".{module_name}", package=__package__)
    else:
        module = importlib.import_module(module_name)
    return getattr(module, class_name).load_state(path)


def config_measurement_sources(path: Path) -> tuple[list[Path], str]:
    """Read source paths and patch ID, not XYZ values, from a training config."""
    config = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("Model run_config.json must contain a JSON object.")
    white_id = config.get("white_id")
    if (isinstance(white_id, bool) or not isinstance(white_id, (str, int, float))
            or not str(white_id).strip()
            or isinstance(white_id, float) and not np.isfinite(white_id)):
        raise ValueError("Model config requires a nonempty white_id.")
    input_files = config.get("input_files")
    if not isinstance(input_files, list) or not input_files:
        raise ValueError("Model config requires a nonempty input_files list.")
    paths = []
    for value in input_files:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Every config input_files entry must be a nonempty file path.")
        source = Path(value).expanduser()
        source = (source if source.is_absolute() else BASE / source).resolve()
        if not source.is_file():
            raise FileNotFoundError(
                f"Config measurement source not found: {source}. "
                "Update input_files in run_config.json if the project moved.")
        if source not in paths:
            paths.append(source)
    return paths, str(white_id).strip()


def predict_xyz_checked(model: Any, rgb: np.ndarray) -> np.ndarray:
    bundle = model.predict_xyz(rgb.reshape(1, 3), warn=False, clip_min_zero=False)
    xyz = np.asarray(bundle.xyz_float, dtype=float).reshape(3)
    if np.any(getattr(bundle, "invalid_mask", False)):
        raise ValueError("RGB->XYZ model flagged its prediction as invalid.")
    if not np.isfinite(xyz).all() or np.any(xyz < 0):
        raise ValueError("RGB->XYZ model produced nonfinite or negative XYZ.")
    return xyz


def evaluate_targets(
    targets: pd.DataFrame,
    xyz_to_rgb_model: Any,
    reference_xyz: np.ndarray,
    rgb_to_xyz_model: Any = None,
    max_delta_e: float | None = None,
) -> pd.DataFrame:
    reference = validate_reference(reference_xyz)
    if max_delta_e is not None:
        if rgb_to_xyz_model is None or not np.isfinite(max_delta_e) or max_delta_e < 0:
            raise ValueError("A finite nonnegative error limit requires an RGB->XYZ model.")
    rows = []
    for source in targets.to_dict("records"):
        row = dict(source)
        row.update(target_xyz_valid=False, gamut_status="invalid_target", in_gamut=None,
                   out_of_gamut=None, out_of_gamut_channels=None, exportable=False,
                   export_status="invalid_target", roundtrip_status="not_checked", error="")
        for name in ["target_X", "target_Y", "target_Z", "pred_r_float", "pred_g_float",
                     "pred_b_float", "pred_r_int", "pred_g_int", "pred_b_int",
                     "delta_e_luv_float", "delta_e_luv_8bit", "xyz_error_8bit"]:
            row[name] = np.nan
        for prefix in ["reproduced_float", "reproduced_8bit"]:
            for name in ["X", "Y", "Z", "L", "u", "v"]:
                row[f"{prefix}_{name}"] = np.nan
        luv = np.array([source[f"target_{name}"] for name in ["L", "u", "v"]], dtype=float)
        try:
            xyz = cie_luv_to_xyz(luv.reshape(1, 3), reference)[0]
        except ValueError as exc:
            row["error"] = str(exc)
            rows.append(row)
            continue
        row["target_xyz_valid"] = True
        row.update(dict(zip(["target_X", "target_Y", "target_Z"], xyz)))
        try:
            bundle = xyz_to_rgb_model.predict_rgb(xyz.reshape(1, 3), warn=False, clip=False)
            raw_rgb = np.asarray(bundle.rgb_float, dtype=float).reshape(3)
            row.update(dict(zip(["pred_r_float", "pred_g_float", "pred_b_float"], raw_rgb)))
            if not np.isfinite(raw_rgb).all():
                raise ValueError("XYZ->RGB model produced nonfinite RGB.")
        except Exception as exc:
            row.update(gamut_status="model_error", export_status="model_error",
                       error=f"{type(exc).__name__}: {exc}")
            rows.append(row)
            continue
        bad_channels = (raw_rgb < 0) | (raw_rgb > 255)
        in_gamut = not bool(bad_channels.any())
        row.update(in_gamut=in_gamut, out_of_gamut=not in_gamut,
                   out_of_gamut_channels=int(bad_channels.sum()),
                   gamut_status="predicted_in_gamut" if in_gamut else "predicted_out_of_gamut")
        if not in_gamut:
            row["export_status"] = "predicted_out_of_gamut"
            rows.append(row)
            continue
        # Do not use bundle.rgb_int: it may already contain clipped codes.
        rgb_int = np.rint(raw_rgb).astype(int)
        row.update(dict(zip(["pred_r_int", "pred_g_int", "pred_b_int"], rgb_int)))
        row.update(exportable=True, export_status="range_check_passed")
        if rgb_to_xyz_model is not None:
            try:
                for suffix, rgb in [("float", raw_rgb), ("8bit", rgb_int)]:
                    predicted_xyz = predict_xyz_checked(rgb_to_xyz_model, rgb)
                    predicted_luv = xyz_to_cie_luv(predicted_xyz.reshape(1, 3), reference)[0]
                    if not np.isfinite(predicted_luv).all():
                        raise ValueError("RGB->XYZ prediction produced nonfinite LUV.")
                    for name, value in zip(["X", "Y", "Z", "L", "u", "v"],
                                           np.concatenate([predicted_xyz, predicted_luv])):
                        row[f"reproduced_{suffix}_{name}"] = float(value)
                    row[f"delta_e_luv_{suffix}"] = float(np.linalg.norm(predicted_luv - luv))
                    if suffix == "8bit":
                        row["xyz_error_8bit"] = float(np.linalg.norm(predicted_xyz - xyz))
                row["roundtrip_status"] = "evaluated"
                if max_delta_e is not None:
                    passed = row["delta_e_luv_8bit"] <= max_delta_e
                    row.update(exportable=bool(passed),
                               export_status="error_limit_passed" if passed else "error_limit_exceeded")
            except Exception as exc:
                row.update(exportable=False, export_status="roundtrip_model_error",
                           roundtrip_status="model_error", error=f"{type(exc).__name__}: {exc}")
        rows.append(row)
    result = pd.DataFrame(rows)
    for name in ["in_gamut", "out_of_gamut"]:
        result[name] = pd.array(result[name], dtype="boolean")
    for name in ["pred_r_int", "pred_g_int", "pred_b_int", "out_of_gamut_channels"]:
        result[name] = pd.array(result[name], dtype="Int64")
    return result


def write_outputs(details: pd.DataFrame, output_root: Path, metadata: dict[str, Any]) -> dict[str, Any]:
    data_dir = output_root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    details.to_csv(data_dir / "target_colors_detailed.csv", index=False)
    details.loc[~details["exportable"]].to_csv(data_dir / "flagged_targets.csv", index=False)
    details[["id", "target_X", "target_Y", "target_Z", "target_xyz_valid"]].to_csv(
        data_dir / "all_target_xyz.tsv", sep="\t", index=False)
    accepted = details.loc[details["exportable"]]
    accepted[["id", "pred_r_int", "pred_g_int", "pred_b_int"]].rename(
        columns={"pred_r_int": "r", "pred_g_int": "g", "pred_b_int": "b"}
    ).to_csv(data_dir / "new_screen_colors_rgb_in_gamut.tsv", sep="\t", index=False)
    accepted[["id", "target_X", "target_Y", "target_Z"]].rename(
        columns={"target_X": "x", "target_Y": "y", "target_Z": "z"}
    ).to_csv(data_dir / "new_screen_colors_xyz_in_gamut.tsv", sep="\t", index=False)
    summary = dict(metadata)
    summary.update(
        n_targets=len(details), n_exported=int(details["exportable"].sum()),
        n_predicted_in_gamut=int(details["in_gamut"].fillna(False).sum()),
        n_predicted_out_of_gamut=int(details["out_of_gamut"].fillna(False).sum()),
        gamut_status_counts={str(k): int(v) for k, v in details["gamut_status"].value_counts().items()},
        export_status_counts={str(k): int(v) for k, v in details["export_status"].value_counts().items()},
        exported_ids=accepted["id"].tolist(),
        excluded_ids=details.loc[~details["exportable"], "id"].tolist(),
        gamut_method="Unclipped XYZ->RGB MLP range check in [0,255]; model estimate only.",
        limitations=[
            "No physical gamut proof or bounded search is performed.",
            "Both in-range and out-of-range predictions can be affected by model error.",
            "Round-trip errors are predictions from the fitted RGB->XYZ model, not measurements.",
            "No white adaptation, luminance rescaling, extra gamma, or gray displacement is applied.",
            "Invalid inputs and model failures are not classified as out of gamut.",
        ],
    )
    (data_dir / "run_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--targets-luv-path", required=True, type=Path, help="CSV with complete L,u,v coordinates.")
    parser.add_argument("--xyz-to-rgb-model-path", "--forward-model-path", dest="xyz_to_rgb_model_path",
                        type=Path, default=CALIBRATION_DATA / "screen_xyz_to_rgb_mlp_model.pth")
    parser.add_argument("--rgb-to-xyz-model-path", "--inverse-model-path", dest="rgb_to_xyz_model_path",
                        type=Path, default=None, help="Optional RGB->XYZ model for forward validation.")
    parser.add_argument("--measured-xyz-path", type=Path, default=None,
                        help="Optional measurement CSV. With --use-measured-white, defaults to "
                             "outputs/02_fit_screen_model/data/combined_measured_xyz_clean.csv.")
    parser.add_argument("--white-id", default="1", help="Measured white patch ID. Default: 1.")
    reference = parser.add_mutually_exclusive_group(required=True)
    reference.add_argument("--reference-white-xyz", nargs=3, type=float, metavar=("Xn", "Yn", "Zn"),
                           help="Original target reference XYZ, in the new model's XYZ units.")
    reference.add_argument("--use-measured-white", action="store_true", help="Explicitly interpret LUV using measured white.")
    reference.add_argument("--reference-config-path", type=Path,
                           help="Use white_id and input_files from this model run_config.json.")
    parser.add_argument("--max-delta-e-luv", type=float, default=None,
                        help="Optional export error limit on rounded RGB; requires RGB->XYZ model.")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.reference_config_path is not None and args.measured_xyz_path is not None:
        parser.error("--reference-config-path obtains its measurement paths from the config; "
                     "do not also pass --measured-xyz-path.")
    if args.max_delta_e_luv is not None:
        if (args.rgb_to_xyz_model_path is None or not np.isfinite(args.max_delta_e_luv)
                or args.max_delta_e_luv < 0):
            parser.error("--max-delta-e-luv requires an RGB->XYZ model and a finite nonnegative value.")
    targets = load_targets(args.targets_luv_path)
    selected_white_id = args.white_id
    if args.reference_config_path is not None:
        measurement_paths, selected_white_id = config_measurement_sources(args.reference_config_path)
        reference_source = "model_config_white"
    else:
        measured_path = args.measured_xyz_path
        if args.use_measured_white and measured_path is None:
            measured_path = CALIBRATION_DATA / "combined_measured_xyz_clean.csv"
        measurement_paths = [measured_path] if measured_path is not None else []
        reference_source = "measured_white" if args.use_measured_white else "explicit_target_reference"
    white, white_count = None, 0
    n_valid_measurements, n_excluded = None, 0
    if measurement_paths:
        frames = []
        for measured_path in measurement_paths:
            frame, excluded = load_measured_xyz(measured_path)
            frames.append(frame)
            n_excluded += excluded
        measured = pd.concat(frames, ignore_index=True)
        n_valid_measurements = len(measured)
        white, white_count = measured_white(measured, selected_white_id,
                                           required=args.reference_white_xyz is None)
    reference = validate_reference(np.asarray(args.reference_white_xyz, dtype=float)) if args.reference_white_xyz is not None else white
    if reference is None:
        raise ValueError("No reference white was resolved.")
    xyz_to_rgb = load_model("xyz_to_rgb_mlp", "XYZToRGBMLP", args.xyz_to_rgb_model_path.resolve())
    rgb_to_xyz = (load_model("rgb_to_xyz_mlp", "RGBToXYZMLP", args.rgb_to_xyz_model_path.resolve())
                  if args.rgb_to_xyz_model_path is not None else None)
    details = evaluate_targets(targets, xyz_to_rgb, reference, rgb_to_xyz, args.max_delta_e_luv)
    summary = write_outputs(details, args.output_root.resolve(), {
        "targets_luv_path": str(args.targets_luv_path.resolve()),
        "xyz_to_rgb_model_path": str(args.xyz_to_rgb_model_path.resolve()),
        "rgb_to_xyz_model_path": str(args.rgb_to_xyz_model_path.resolve()) if args.rgb_to_xyz_model_path else None,
        "measured_xyz_path": str(measurement_paths[0].resolve()) if len(measurement_paths) == 1 else None,
        "measurement_source_paths": [str(path.resolve()) for path in measurement_paths],
        "reference_config_path": str(args.reference_config_path.resolve()) if args.reference_config_path else None,
        "reference_source": reference_source,
        "reference_white_xyz": reference.tolist(),
        "measured_white_xyz": white.tolist() if white is not None else None,
        "white_id": selected_white_id, "n_white_measurements": white_count,
        "n_valid_measurements": n_valid_measurements, "n_excluded_measurements": n_excluded,
        "max_delta_e_luv_8bit": args.max_delta_e_luv,
    })
    print("Reference XYZ:", reference.tolist())
    print("Reference mode:", summary["reference_source"])
    print("Targets:", summary["n_targets"], "| Predicted in gamut:", summary["n_predicted_in_gamut"],
          "| Predicted out of gamut:", summary["n_predicted_out_of_gamut"], "| Exported:", summary["n_exported"])
    print("Gamut check is model-predicted; no targets were clipped.")
    if n_excluded:
        print(f"Excluded {n_excluded} invalid measurement rows before selecting white.")
    if rgb_to_xyz is None:
        print("No RGB->XYZ validation requested; only the inverse-model RGB range was checked.")
    if summary["excluded_ids"]:
        print("See flagged_targets.csv for excluded targets and reasons.")
    print("Saved outputs to:", args.output_root.resolve() / "data")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
