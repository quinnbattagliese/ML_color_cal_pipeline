# SampleTest Color Workflow

This package organizes the existing SampleTest scripts behind a desktop window. The original measurement, model, mapping, conversion, error, and plotting scripts are copied into `engine/` without edits. The added UI and workflow helpers only launch those scripts, arrange their files, and retain the IDs required for comparison.

## Start on macOS

In Terminal or the VS Code terminal, move into this folder and run:

```bash
bash setup_mac.sh
```

Use Python 3.10 or newer. That creates a `.venv` inside this folder and installs the analysis dependencies without an administrator password. Start the window with:

```bash
bash run_app_mac.sh
```

Tkinter must be present in the Python installation used to create the environment. The setup script checks this first. If it is missing, use a Python installation that includes Tcl/Tk; do not try to install Tkinter with `pip`.

On Windows, run `setup_windows.bat` once and then `run_app_windows.bat`.

## The four tabs

### 1. Measure Spectra

Select a tab-delimited RGB file with `id`, `r`, `g`, and `b` columns. The mapper's `*_rgb.tsv` exports already have this format. The included `pr_measure.py` records repetitions and wavelengths to a CSV with columns:

`rep,id,r,g,b,nm,power`

This step needs the PR655/PR670, the configured display and serial port, PsychoPy, and the PhotoResearch driver package in the same Python environment. These device dependencies are not required to open the rest of the app.

### 2. Train Models

Choose one or more measured spectra or XYZ CSVs for one model. The original trainer supports both schemas and saves its forward XYZ→RGB model, inverse RGB→XYZ model, split files, metrics, and training plots under the chosen model folder. Use a folder name such as `hex_lattice_52` or `sobol_102` so the target-mapping tab can find it. Training-set optimization is reserved for later; this package does not generate adaptive RGB samples.

The trainer's existing CMF setting is shown in the interface. If the input is already XYZ, that setting is not used for a spectra conversion.

### 3. Get Targets

Choose a CIELUV target CSV and a model root containing folders in the format `<sampling>_<size>/data/screen_xyz_to_rgb_mlp_model.pth`. The package includes the current saved models under `models/pretrained/`; new models from the app are saved under `workspace/02_models/`.

Enter the same XYZ reference white that defines the target LUV values, or choose a shared measured XYZ file and white-patch ID. Outputs include each model's RGB TSV, detailed gamut report, mapper summary, and an ID-aligned `target_luv/` folder. Out-of-gamut targets remain in the detailed report and are not added to the RGB export.

### 4. Analyze & Plot

Select measured spectra or XYZ files, the mapped target LUV file/folder, and the target's reference-white XYZ. For spectral input, this step calls the original CIE Judd SPD→XYZ converter. XYZ data skips that conversion. The original repetition-averaging and XYZ→LUV functions are then called unchanged.

The original XYZ→LUV function writes an LUV-only, headerless file. The wrapper checks that its row count matches the averaged XYZ file and restores `ID,R,G,B` from those rows, producing `ID,R,G,B,L,U,V`. The existing error script then joins target and measured values by ID and writes its established error-results columns. It does not match by row number.

Each analysis run has this layout:

```text
workspace/04_analysis/<run>/
├── 02_xyz/                 # XYZ conversion output (if input was spectra)
├── 03_xyz_averaged/        # Original repetition averages
├── 04_luv_measured/        # LUV plus retained ID and RGB
├── 05_error_results/       # Existing target-vs-measured error CSVs
├── 06_plots/               # Per-file PNGs and interactive HTML
└── process_manifest.json   # Inputs, CMF, white, and output paths
```

The comparison section takes a folder of error-results CSVs and an optional explicit standard reference. It writes the existing comparison summary and plots, including standard-relative percentage plots when the standard file is supplied. Use **Open interactive plot(s)** after an analysis to select an HTML plot to open in your browser.

## Recommended sequence

1. Use existing RGB sample TSVs, or target-mapper RGB TSVs, in **Measure Spectra**.
2. For a new model, select its measured spectra/XYZ files in **Train Models**.
3. Use the model root, target LUV file, and reference white in **Get Targets**.
4. Measure the exported RGB TSVs, then select those measurement files and the generated `target_luv/` folder in **Analyze & Plot**.
5. Compare multiple error-results folders in the lower half of **Analyze & Plot**.

The XYZ white point and XYZ measurements must use the same scale. The interface does not infer or silently replace the reference white. Record the white-point XYZ used to define each target set and use that same reference when mapping and analyzing those targets.

## Folder guide

| Folder | Contents |
|---|---|
| `app/` | Tkinter desktop interface |
| `engine/bin/` | Original measurement, conversion, error, and plotting scripts |
| `engine/calibration/` | Original trainer, direct mapper, and MLP classes |
| `engine/color_matching_functions/` | CIE 1931 and CIE Judd files used by the original scripts |
| `engine/calibration/targets/` | Included CIELUV target tables |
| `models/pretrained/` | Existing trained checkpoints and the XYZ data used by their training runs |
| `examples/training_inputs/` | Existing measured XYZ inputs for training |
| `examples/current_results/` | Existing error CSVs, comparison summary, and example figures |
| `workflow/` | File orchestration and ID-preserving schema helpers only |
| `workspace/` | Writable location for all new runs |

The original scripts are listed with SHA-256 hashes in `SOURCE_MANIFEST.csv`. The included trained checkpoints and their training XYZ files are listed in `MODEL_MANIFEST.csv`; the checkpoint copies are byte-identical to those in the uploaded folder.
