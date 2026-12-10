#!/usr/bin/env python3
"""Compare error-results files by calibration input-set size and method.

The script makes four summary figures and delegates the per-file 3D LUV gamut
figures to the existing plot_luv_error_results.py script:

1. Mean error vs. calibration input-set size, with separate Sobol/hex lines.
2. Mean error by calibration method: standard, ML Sobol, and ML hex lattice.
3. Percent error change vs. the standard method by input-set size.
4. Percent error change vs. the standard method by calibration method.
5. Per-file 3D LUV residual and single-point color-difference plots, including
   interactive HTML, matching plot_luv_error_results.py.

Percent change is 100 * (method error - standard error) / standard error.
The comparison uses only target IDs present in both a file and the selected
standard file. Negative values mean lower error than the standard method.
The CSV summary retains the original all-available-target metrics and adds
common-ID baselines, common target counts, percent-change columns, and an
equal-weight mean of the L*, u*, and v* channel percent changes. That composite
is distinct from percent change in the overall raw mean absolute residual.

"Overall residual" is mean absolute residual across the L*, u*, and v*
coordinates. Per-channel values are mean absolute residuals. Using absolute
residuals avoids positive and negative errors cancelling one another.

Example:
    python plot_error_comparison_percent.py \
        --input-folder ./error_results \
        --standard-file ./wrapping_something_LUV_with_target_IDs_error_results.csv \
        --output-folder ./error_comparison

The input folder is searched recursively. A standard/traditional error file
can be in that folder or supplied with --standard-file. The existing
plot_luv_error_results.py must be beside this script, or its path can be passed
with --gamut-plotter. The 3D plots use a shared residual color scale across all
loaded error files, as implemented by that plotting script.

Requires Python 3.9+, pandas, numpy, and matplotlib.
"""

import argparse
import importlib.util
import re
import shutil
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


REQUIRED_COLUMNS = {
    "id", "r", "g", "b",
    "target_l", "target_u", "target_v",
    "measured_l", "measured_u", "measured_v",
    "res_l", "res_u", "res_v", "sp_color_diff",
}

METRICS = [
    ("overall_residual_mae", "Overall mean absolute LUV residual"),
    ("mean_abs_res_l", "Mean absolute L* residual"),
    ("mean_abs_res_u", "Mean absolute u* residual"),
    ("mean_abs_res_v", "Mean absolute v* residual"),
    ("mean_sp_color_diff", "Mean single-point color difference (ΔE*uv)"),
]
PERCENT_METRICS = [
    (
        "pct_error_change_vs_standard_overall_residual_mae",
        "Percent change in overall mean absolute LUV residual",
    ),
    (
        "equal_weight_mean_channel_pct_change_vs_standard",
        "Equal-weight mean of channel percent changes",
    ),
    (
        "pct_error_change_vs_standard_mean_abs_res_l",
        "Percent change in mean absolute L* residual",
    ),
    (
        "pct_error_change_vs_standard_mean_abs_res_u",
        "Percent change in mean absolute u* residual",
    ),
    (
        "pct_error_change_vs_standard_mean_abs_res_v",
        "Percent change in mean absolute v* residual",
    ),
    (
        "pct_error_change_vs_standard_mean_sp_color_diff",
        "Percent change in mean single-point ΔE*uv",
    ),
]

METHOD_ORDER = ["Standard", "ML Sobol", "ML Hex lattice"]
METHOD_COLORS = {
    "Standard": "#555555",
    "ML Sobol": "#0072B2",
    "ML Hex lattice": "#D55E00",
}
SAMPLING_ORDER = ["sobol", "hex_lattice"]
SAMPLING_COLORS = {
    "sobol": METHOD_COLORS["ML Sobol"],
    "hex_lattice": METHOD_COLORS["ML Hex lattice"],
}
SAMPLING_LABELS = {
    "sobol": "Machine learning · Sobol",
    "hex_lattice": "Machine learning · Hex lattice",
}


def classify_file(path, explicit_standard=False):
    """Return (calibration method, sampling method, training size)."""
    if explicit_standard:
        return "Standard", "standard", np.nan

    stem = path.stem.lower().replace("-", "_")
    searchable = (str(path.parent) + " " + path.stem).lower().replace("-", "_")
    size_match = re.search(r"(?:hex[_ ]?lattice|sobol)_(\d+)", searchable)

    # Prefer a method explicitly named in the file over a broad parent-folder
    # name (for example, a wrapping_something file stored in an old-white folder).
    if any(word in stem for word in ("wrapping", "traditional", "standard")):
        return "Standard", "standard", np.nan
    if "hex_lattice" in searchable or "hex lattice" in searchable:
        size = int(size_match.group(1)) if size_match else np.nan
        return "ML Hex lattice", "hex_lattice", size
    if "sobol" in searchable:
        size = int(size_match.group(1)) if size_match else np.nan
        return "ML Sobol", "sobol", size
    if any(word in searchable for word in ("wrapping", "traditional", "standard")):
        return "Standard", "standard", np.nan

    raise ValueError(
        f"Cannot identify the method or training size from {path.name}. "
        "Use filenames such as hex_lattice_52_... or sobol_52_..., or pass "
        "a standard file with --standard-file."
    )


def discover_files(input_path, standard_file=None):
    """Find error-results CSVs and add an optional standard file."""
    input_path = input_path.expanduser().resolve()
    if input_path.is_file():
        files = [input_path]
    elif input_path.is_dir():
        files = sorted(
            path for path in input_path.rglob("*.csv")
            if path.name.lower().endswith("_error_results.csv")
        )
    else:
        raise ValueError(f"Input folder or file does not exist: {input_path}")

    if standard_file is not None:
        standard_file = standard_file.expanduser().resolve()
        if not standard_file.is_file():
            raise ValueError(f"Standard error-results file does not exist: {standard_file}")
        files.append(standard_file)

    files = list(dict.fromkeys(path.resolve() for path in files))
    if not files:
        raise ValueError(f"No *_error_results.csv files found under {input_path}")
    return files, standard_file


def read_error_results(path):
    """Read one error-results CSV and standardize its column names."""
    frame = pd.read_csv(path, encoding="utf-8-sig")
    frame.columns = [str(column).strip().lower() for column in frame.columns]
    if len(set(frame.columns)) != len(frame.columns):
        raise ValueError(f"{path} has column names that collide after case normalization.")

    missing = sorted(REQUIRED_COLUMNS - set(frame.columns))
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")

    numeric_columns = sorted(REQUIRED_COLUMNS)
    for column in numeric_columns:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    if frame[numeric_columns].isna().any().any():
        bad_columns = [column for column in numeric_columns if frame[column].isna().any()]
        raise ValueError(f"{path} has blank or nonnumeric values in: {bad_columns}")
    if frame.empty:
        raise ValueError(f"{path} contains no rows.")
    if frame["id"].duplicated().any():
        examples = frame.loc[frame["id"].duplicated(), "id"].head(5).tolist()
        raise ValueError(f"{path} has duplicate IDs (examples: {examples}).")

    frame["overall_abs_residual"] = frame[["res_l", "res_u", "res_v"]].abs().mean(axis=1)
    # The source file is left unchanged; only this in-memory copy is normalized.
    return frame


def summarize_file(path, frame, explicit_standard=False):
    method, sampling, training_size = classify_file(path, explicit_standard)
    return {
        "source_file": path.name,
        "source_path": str(path.resolve()),
        "calibration_method": method,
        "sampling_method": sampling,
        "training_size": training_size,
        "n_targets": int(len(frame)),
        "overall_residual_mae": float(frame["overall_abs_residual"].mean()),
        "mean_abs_res_l": float(frame["res_l"].abs().mean()),
        "mean_abs_res_u": float(frame["res_u"].abs().mean()),
        "mean_abs_res_v": float(frame["res_v"].abs().mean()),
        "mean_sp_color_diff": float(frame["sp_color_diff"].mean()),
    }


def metric_means(frame):
    """Return the five error metrics for the rows in one frame."""
    return {
        "overall_residual_mae": float(frame["overall_abs_residual"].mean()),
        "mean_abs_res_l": float(frame["res_l"].abs().mean()),
        "mean_abs_res_u": float(frame["res_u"].abs().mean()),
        "mean_abs_res_v": float(frame["res_v"].abs().mean()),
        "mean_sp_color_diff": float(frame["sp_color_diff"].mean()),
    }


def add_standard_relative_metrics(summary, frames_by_path, standard_reference_path):
    """Add percent changes using standard and method results on shared IDs."""
    summary = summary.copy()
    summary["standard_reference_file"] = (
        standard_reference_path.name if standard_reference_path is not None else ""
    )
    summary["standard_reference_path"] = (
        str(standard_reference_path.resolve())
        if standard_reference_path is not None else ""
    )
    summary["n_common_targets_vs_standard"] = np.nan
    summary["equal_weight_mean_channel_pct_change_vs_standard"] = np.nan

    for metric, _ in METRICS:
        summary[f"standard_baseline_common_ids_{metric}"] = np.nan
        summary[f"pct_error_change_vs_standard_{metric}"] = np.nan

    if standard_reference_path is None:
        return summary

    standard_key = str(standard_reference_path.resolve())
    if standard_key not in frames_by_path:
        raise ValueError(
            f"Standard reference file was not loaded: {standard_reference_path}"
        )

    standard_frame = frames_by_path[standard_key]
    standard_ids = set(standard_frame["id"].astype(int).tolist())

    for index, record in summary.iterrows():
        source_path = record["source_path"]
        frame = frames_by_path[source_path]
        frame_ids = set(frame["id"].astype(int).tolist())
        common_ids = standard_ids & frame_ids
        if not common_ids:
            continue

        common_mask = frame["id"].astype(int).isin(common_ids)
        standard_mask = standard_frame["id"].astype(int).isin(common_ids)
        file_metrics = metric_means(frame.loc[common_mask])
        baseline_metrics = metric_means(standard_frame.loc[standard_mask])
        summary.at[index, "n_common_targets_vs_standard"] = len(common_ids)

        for metric, _ in METRICS:
            baseline = baseline_metrics[metric]
            value = file_metrics[metric]
            summary.at[index, f"standard_baseline_common_ids_{metric}"] = baseline
            if source_path == standard_key:
                percent_change = 0.0
            elif baseline > 0.0:
                percent_change = 100.0 * (value - baseline) / baseline
            else:
                percent_change = np.nan
            summary.at[index, f"pct_error_change_vs_standard_{metric}"] = percent_change

    channel_percent_columns = [
        "pct_error_change_vs_standard_mean_abs_res_l",
        "pct_error_change_vs_standard_mean_abs_res_u",
        "pct_error_change_vs_standard_mean_abs_res_v",
    ]
    summary["equal_weight_mean_channel_pct_change_vs_standard"] = summary[
        channel_percent_columns
    ].mean(axis=1, skipna=False)

    return summary


def _new_summary_figure(title, visible_metrics=5):
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), constrained_layout=True)
    axes = list(axes.flat)
    for ax in axes[visible_metrics:]:
        ax.set_visible(False)
    fig.suptitle(title, fontsize=15)
    return fig, axes


def plot_error_vs_training_size(summary, output_path):
    """Plot five average-error metrics against calibration input-set size."""
    fig, axes = _new_summary_figure("Error vs. calibration input-set size")
    for ax, (metric, label) in zip(axes, METRICS):
        for sampling in SAMPLING_ORDER:
            subset = summary[
                (summary["sampling_method"] == sampling)
                & summary["training_size"].notna()
            ]
            if subset.empty:
                continue
            grouped = subset.groupby("training_size")[metric].agg(["mean", "std", "count"])
            grouped = grouped.sort_index()
            error = grouped["std"].fillna(0).to_numpy()
            yerr = error if (grouped["count"] > 1).any() else None
            ax.errorbar(
                grouped.index.to_numpy(dtype=float), grouped["mean"].to_numpy(),
                yerr=yerr, marker="o", linewidth=2, capsize=3,
                color=SAMPLING_COLORS[sampling],
                label=SAMPLING_LABELS[sampling],
            )
        ax.set_title(label)
        ax.set_xlabel("Calibration input-set size (colors)")
        ax.set_ylabel("Mean error")
        ax.grid(True, alpha=0.25)
    if axes[0].has_data():
        axes[0].legend(fontsize=8)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_average_error_by_method(summary, output_path):
    """Compare method-level averages, showing each CSV's average as a point."""
    fig, axes = _new_summary_figure("Average error vs. calibration method")
    methods = [method for method in METHOD_ORDER if method in set(summary["calibration_method"])]
    if not methods:
        raise ValueError("No recognized calibration methods found in the input files.")

    x_values = np.arange(len(methods), dtype=float)
    for ax, (metric, label) in zip(axes, METRICS):
        for x, method in zip(x_values, methods):
            values = summary.loc[summary["calibration_method"] == method, metric].to_numpy(dtype=float)
            mean = float(values.mean())
            std = float(values.std(ddof=1)) if len(values) > 1 else 0.0
            ax.bar(
                x, mean, width=0.58, color=METHOD_COLORS[method], alpha=0.72,
                yerr=std if len(values) > 1 else None, capsize=4,
            )
            offsets = np.linspace(-0.15, 0.15, len(values)) if len(values) > 1 else np.array([0.0])
            ax.scatter(
                np.full(len(values), x) + offsets, values,
                s=28, facecolors="white", edgecolors=METHOD_COLORS[method],
                linewidths=1.2, zorder=3,
            )
        ax.set_title(label)
        ax.set_ylabel("Mean error")
        ax.set_xticks(x_values)
        display_labels = {
            "Standard": "Standard",
            "ML Sobol": "ML\nSobol",
            "ML Hex lattice": "ML\nHex lattice",
        }
        ax.set_xticklabels([display_labels[method] for method in methods])
        ax.grid(True, axis="y", alpha=0.25)
    fig.text(
        0.5, 0.005,
        "Bars show the equal-weight mean of file-level averages; dots show individual files/training sizes.",
        ha="center", fontsize=9,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_percent_change_vs_training_size(summary, output_path):
    """Plot each file's percent error change from Standard by input-set size."""
    fig, axes = _new_summary_figure(
        "Percent error change vs. Standard by input-set size",
        visible_metrics=len(PERCENT_METRICS),
    )
    for ax, (metric, label) in zip(axes, PERCENT_METRICS):
        for sampling in SAMPLING_ORDER:
            subset = summary[
                (summary["sampling_method"] == sampling)
                & summary["training_size"].notna()
            ]
            if subset.empty:
                continue
            grouped = subset.groupby("training_size")[metric].agg(["mean", "std", "count"])
            grouped = grouped.dropna(subset=["mean"]).sort_index()
            if grouped.empty:
                continue
            error = grouped["std"].fillna(0).to_numpy()
            yerr = error if (grouped["count"] > 1).any() else None
            ax.errorbar(
                grouped.index.to_numpy(dtype=float), grouped["mean"].to_numpy(),
                yerr=yerr, marker="o", linewidth=2, capsize=3,
                color=SAMPLING_COLORS[sampling],
                label=SAMPLING_LABELS[sampling],
            )
        ax.axhline(0.0, color="#555555", linestyle="--", linewidth=1)
        ax.set_title(label)
        ax.set_xlabel("Calibration input-set size (colors)")
        ax.set_ylabel("Error change vs. Standard (%)")
        ax.grid(True, alpha=0.25)
    if axes[0].has_data():
        axes[0].legend(fontsize=8)
    fig.text(
        0.5, 0.005,
        "Percent change = 100 × (method error − Standard error) / Standard error; "
        "negative values indicate lower error. Equal-weight channel summary is the mean of L*, u*, "
        "and v* percent changes. Comparisons use IDs shared with Standard.",
        ha="center", fontsize=8,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_percent_change_by_method(summary, output_path):
    """Compare per-file percent error changes from the Standard baseline."""
    fig, axes = _new_summary_figure(
        "Percent error change vs. Standard by method",
        visible_metrics=len(PERCENT_METRICS),
    )
    methods = [method for method in METHOD_ORDER if method in set(summary["calibration_method"])]
    if not methods:
        raise ValueError("No recognized calibration methods found in the input files.")

    x_values = np.arange(len(methods), dtype=float)
    for ax, (metric, label) in zip(axes, PERCENT_METRICS):
        for x, method in zip(x_values, methods):
            values = summary.loc[
                summary["calibration_method"] == method, metric
            ].dropna().to_numpy(dtype=float)
            if values.size == 0:
                continue
            mean = float(values.mean())
            std = float(values.std(ddof=1)) if len(values) > 1 else 0.0
            ax.bar(
                x, mean, width=0.58, color=METHOD_COLORS[method], alpha=0.72,
                yerr=std if len(values) > 1 else None, capsize=4,
            )
            offsets = np.linspace(-0.15, 0.15, len(values)) if len(values) > 1 else np.array([0.0])
            ax.scatter(
                np.full(len(values), x) + offsets, values,
                s=28, facecolors="white", edgecolors=METHOD_COLORS[method],
                linewidths=1.2, zorder=3,
            )
        ax.axhline(0.0, color="#555555", linestyle="--", linewidth=1)
        ax.set_title(label)
        ax.set_ylabel("Error change vs. Standard (%)")
        ax.set_xticks(x_values)
        display_labels = {
            "Standard": "Standard",
            "ML Sobol": "ML\nSobol",
            "ML Hex lattice": "ML\nHex lattice",
        }
        ax.set_xticklabels([display_labels[method] for method in methods])
        ax.grid(True, axis="y", alpha=0.25)
    fig.text(
        0.5, 0.005,
        "Negative values indicate lower error than Standard. Dots show individual files/training sizes; "
        "equal-weight channel summary averages L*, u*, and v* percent changes. Comparisons use IDs "
        "shared with the Standard reference file.",
        ha="center", fontsize=8,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def load_gamut_plotter(path):
    """Load the existing per-file 3D LUV plotting script without changing it."""
    path = path.expanduser().resolve()
    if not path.is_file():
        raise ValueError(
            f"3D plotting helper not found: {path}. Keep plot_luv_error_results.py "
            "beside this script or pass --gamut-plotter /path/to/plot_luv_error_results.py."
        )
    spec = importlib.util.spec_from_file_location("luv_error_plotter_for_comparison", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Cannot load 3D plotting helper: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not callable(getattr(module, "create_plots", None)):
        raise ValueError(f"{path} does not expose create_plots(input_path, output_folder).")
    return module


def create_gamut_plots(files, summary, output_folder, helper_path):
    """Run the existing gamut plotter over a staged copy of selected files.

    Staging all files under one temporary root lets the helper calculate the
    same absolute-residual and ΔE color scales across every selected method.
    Original CSVs are only read; the temporary copies are discarded afterward.
    """
    plotter = load_gamut_plotter(helper_path)
    output_folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="error_comparison_inputs_") as temp_name:
        staging = Path(temp_name)
        records_by_path = {
            record["source_path"]: record for record in summary.to_dict("records")
        }
        for index, path in enumerate(files, start=1):
            record = records_by_path[str(path.resolve())]
            if record["sampling_method"] == "standard":
                group = "standard"
            else:
                group = record["sampling_method"]
            size = record["training_size"]
            size_label = "standard" if pd.isna(size) else str(int(size))
            destination = staging / f"{group}_{size_label}_{index:03d}" / path.name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, destination)
        return plotter.create_plots(staging, output_folder)


def build_parser():
    parser = argparse.ArgumentParser(
        description=(
            "Compare Sobol and hex-lattice calibration input sets, standard-relative "
            "errors, and 3D LUV residual plots."
        )
    )
    parser.add_argument(
        "--input-folder", "--input", required=True, type=Path,
        help="Folder containing *_error_results.csv files (searched recursively).",
    )
    parser.add_argument(
        "--standard-file", type=Path,
        help=(
            "Standard/traditional reference error-results CSV. Select it explicitly "
            "when multiple standard files are present."
        ),
    )
    parser.add_argument(
        "--output-folder", "--output", required=True, type=Path,
        help="Folder for summary CSV, comparison PNGs, and per-file 3D LUV plots.",
    )
    parser.add_argument(
        "--gamut-plotter", type=Path,
        default=Path(__file__).resolve().with_name("plot_luv_error_results.py"),
        help="Existing 3D plot script (default: beside this script).",
    )
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        files, standard_file = discover_files(args.input_folder, args.standard_file)
        records = []
        frames_by_path = {}
        for path in files:
            is_standard = standard_file is not None and path.resolve() == standard_file.resolve()
            frame = read_error_results(path)
            frames_by_path[str(path.resolve())] = frame
            records.append(summarize_file(path, frame, explicit_standard=is_standard))

        summary = pd.DataFrame(records)
        summary = summary.sort_values(
            ["calibration_method", "training_size", "source_file"],
            na_position="first",
        ).reset_index(drop=True)

        standard_paths = summary.loc[
            summary["calibration_method"] == "Standard", "source_path"
        ].tolist()
        if standard_file is not None:
            standard_reference_path = standard_file.resolve()
        elif len(standard_paths) == 1:
            standard_reference_path = Path(standard_paths[0])
        elif len(standard_paths) > 1:
            standard_reference_path = None
            print(
                "WARNING: multiple standard files were found. Percent-change plots "
                "need one reference; pass the wrapping_something file with --standard-file."
            )
        else:
            standard_reference_path = None

        summary = add_standard_relative_metrics(
            summary, frames_by_path, standard_reference_path
        )
        output = args.output_folder.expanduser().resolve()
        output.mkdir(parents=True, exist_ok=True)

        summary_path = output / "error_comparison_summary.csv"
        summary.to_csv(summary_path, index=False)
        training_plot = output / "error_vs_training_size.png"
        method_plot = output / "average_error_vs_calibration_method.png"
        plot_error_vs_training_size(summary, training_plot)
        plot_average_error_by_method(summary, method_plot)

        percent_training_plot = None
        percent_method_plot = None
        if standard_reference_path is not None:
            percent_training_plot = output / "percent_error_change_vs_training_size.png"
            percent_method_plot = output / "percent_error_change_vs_calibration_method.png"
            plot_percent_change_vs_training_size(summary, percent_training_plot)
            plot_percent_change_by_method(summary, percent_method_plot)
        else:
            print(
                "WARNING: no single standard reference file was selected. The summary "
                "contains blank percent-change fields, and relative plots were skipped."
            )

        if "Standard" not in set(summary["calibration_method"]):
            print(
                "WARNING: no standard/traditional file was found. The calibration-method "
                "figure will omit Standard; pass --standard-file to include it."
            )
        if summary["n_targets"].nunique() > 1:
            print(
                "WARNING: result files contain different numbers of targets. "
                "Each file's averages use its available rows; review n_targets in the summary CSV."
            )
        for sampling in SAMPLING_ORDER:
            if sampling not in set(summary["sampling_method"]):
                print(f"WARNING: no {sampling} result files were found.")

        gamut_outputs = create_gamut_plots(
            files, summary, output / "gamut_plots", args.gamut_plotter
        )
    except (OSError, ValueError, pd.errors.ParserError, ImportError) as exc:
        raise SystemExit(f"Error: {exc}") from None

    print(f"Loaded {len(files)} error-results files.")
    print(f"Summary table: {summary_path}")
    print(f"Input-set-size plot: {training_plot}")
    print(f"Calibration-method plot: {method_plot}")
    if percent_training_plot is not None:
        print(f"Percent-change training-size plot: {percent_training_plot}")
        print(f"Percent-change calibration-method plot: {percent_method_plot}")
    print(f"Created {len(gamut_outputs)} per-file 3D plot outputs in {output / 'gamut_plots'}")


if __name__ == "__main__":
    main()
