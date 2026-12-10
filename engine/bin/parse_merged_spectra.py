"""Split recorded spectra into one CSV per RGB sample file.

Run with Python 3.9+ and pandas. Use --help for command-line options.
Each recorded-spectra output has exactly these columns:
    rep, id, r, g, b, nm, power
The rep and id values come from the merged spectra file. Sample-file IDs
are used internally for matching reports, not included in spectra outputs.
"""

import argparse
from pathlib import Path

import pandas as pd


RGB = ["R", "G", "B"]
RESERVED = {"sample_id", "__sample_row", "__spectra_row"}


def load_file(pathname: Path) -> pd.DataFrame:
    """Read CSV/TSV, normalize RGB headers, and validate 8-bit RGB values."""
    pathname = Path(pathname)
    if pathname.suffix.lower() not in {".csv", ".tsv"}:
        raise ValueError(f"Expected a .csv or .tsv file: {pathname}")

    # Keep measurement text and IDs (including leading zeros) unchanged.
    df = pd.read_csv(
        pathname,
        sep="\t" if pathname.suffix.lower() == ".tsv" else ",",
        dtype=str,
        keep_default_na=False,
        encoding="utf-8-sig",
    )
    df.columns = df.columns.str.strip()
    df = df.rename(columns={c: c.upper() for c in df.columns if c.upper() in RGB})
    if df.columns.duplicated().any():
        raise ValueError(f"Duplicate column names after normalizing headers: {pathname}")
    missing = [c for c in RGB if c not in df.columns]
    if missing:
        raise ValueError(f"{pathname}: missing RGB columns: {', '.join(missing)}")

    for column in RGB:
        values = pd.to_numeric(df[column], errors="coerce")
        valid = values.notna() & values.between(0, 255) & values.mod(1).eq(0)
        if not valid.all():
            rows = ", ".join(str(i + 2) for i in df.index[~valid][:5])
            raise ValueError(
                f"{pathname}: {column} must contain integers from 0 to 255 "
                f"(invalid data at CSV/TSV row(s) {rows})."
            )
        df[column] = values.astype("int64")
    return df


def arrange_files(folders: list[Path]) -> dict[str, list[Path]]:
    """Collect CSV/TSV samples directly inside each supplied folder."""
    output_files = {}
    seen_folders = set()
    used_names = set()
    for folder in folders:
        folder = folder.expanduser().resolve()
        if not folder.is_dir():
            raise ValueError(f"Sample folder does not exist: {folder}")
        if folder in seen_folders:
            continue
        seen_folders.add(folder)
        if folder.name.casefold() in used_names:
            raise ValueError(
                f"Sample folders must have different names; rename one of the "
                f"folders named {folder.name!r} to avoid output collisions."
            )
        used_names.add(folder.name.casefold())
        files = sorted(
            (p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in {".tsv", ".csv"}),
            key=lambda p: p.name.lower(),
        )
        stems = [p.stem.casefold() for p in files]
        if len(stems) != len(set(stems)):
            raise ValueError(f"Sample files must have different stems in {folder}.")
        if not files:
            raise ValueError(f"No .tsv or .csv sample files found in {folder}")
        output_files[folder.name] = files
    return output_files


def parse_merged_spectra(
    spectra_file: Path, sample_folders: list[Path], output_folder: Path
) -> None:
    """Match RGB and save spectra as rep,id,r,g,b,nm,power.

    Retain every matching spectra row, including repetitions and wavelengths.
    Preserve rep/id from the merged spectra; omit the internal sample_id.
    """
    spectra_file = spectra_file.expanduser().resolve()
    output_folder = output_folder.expanduser().resolve()
    sample_files = arrange_files(sample_folders)

    # Keep output away from sample inputs, including on subsequent runs.
    for folder_name, files in sample_files.items():
        source_folder = files[0].parent
        destination = output_folder / folder_name
        if destination == source_folder or source_folder in destination.parents:
            raise ValueError("Choose an output folder outside the sample folders.")
        if spectra_file in files:
            raise ValueError("Keep the merged spectra file outside the sample folders.")

    spectra = load_file(spectra_file)
    if spectra.empty:
        raise ValueError(f"The merged spectra file has no data rows: {spectra_file}")
    conflicts = RESERVED.intersection(c.casefold() for c in spectra.columns)
    if conflicts:
        raise ValueError(
            "Rename these reserved columns in the merged spectra file: "
            + ", ".join(sorted(conflicts))
        )

    # Select by column name, then write exactly the converter's required schema.
    # Keep uppercase RGB internally because the merge uses those names.
    output_columns = ["rep", "id", *RGB, "nm", "power"]
    missing_columns = [column for column in output_columns if column not in spectra.columns]
    if missing_columns:
        raise ValueError(
            f"{spectra_file}: missing required spectra columns: {', '.join(missing_columns)}"
        )

    spectra["__spectra_row"] = range(len(spectra))
    available_rgb = pd.MultiIndex.from_frame(spectra[RGB])
    file_count = 0
    missing_count = 0

    for folder_name, files in sample_files.items():
        destination = output_folder / folder_name
        destination.mkdir(parents=True, exist_ok=True)

        for sample_file in files:
            samples = load_file(sample_file)
            id_columns = [c for c in samples.columns if c.casefold() == "id"]
            if len(id_columns) > 1:
                raise ValueError(f"More than one ID column in {sample_file}")
            sample_ids = (
                samples[id_columns[0]] if id_columns else range(1, len(samples) + 1)
            )
            keys = samples[RGB].copy()
            keys.insert(0, "sample_id", sample_ids)
            keys["__sample_row"] = range(len(keys))

            found = pd.MultiIndex.from_frame(keys[RGB]).isin(available_rgb)
            missing = keys.loc[~found, ["sample_id", *RGB]]
            # Multiple matches are intentional: retain repeat measurements and
            # long-format spectra with one row per wavelength.
            matched = keys.merge(spectra, on=RGB, how="inner", sort=False)
            matched = matched.sort_values(["__sample_row", "__spectra_row"])
            output_path = destination / f"{sample_file.stem}_recorded_spectra.csv"
            output = matched[output_columns].rename(
                columns={"R": "r", "G": "g", "B": "b"}
            )
            output.to_csv(output_path, index=False)

            missing_path = destination / f"{sample_file.stem}_missing_rgb.tsv"
            if not missing.empty:
                missing.to_csv(missing_path, sep="\t", index=False)
            elif missing_path.exists():
                # Remove a report from an earlier run if all colors now match.
                missing_path.unlink()

            file_count += 1
            missing_count += len(missing)
            print(
                f"{sample_file.name}: {int(found.sum())}/{len(samples)} sample rows "
                f"matched; {len(matched)} spectra rows written -> {output_path}"
            )
            if not missing.empty:
                print(f"  Missing {len(missing)} sample rows; see {missing_path}")

    print(f"Done: {file_count} spectra files; {missing_count} missing sample rows in total.")


def arg_parse() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create one recorded-spectra CSV per sample CSV/TSV by matching RGB."
    )
    parser.add_argument("--spectra_file", type=Path, required=True, help="Merged spectra CSV/TSV")
    parser.add_argument(
        "--sample_folders", type=Path, nargs="+", required=True,
        help="Folders containing sample CSV/TSV files (direct children only)",
    )
    parser.add_argument("--output_folder", type=Path, required=True, help="Destination folder")
    return parser.parse_args()


def main() -> None:
    args = arg_parse()
    try:
        parse_merged_spectra(args.spectra_file, args.sample_folders, args.output_folder)
    except (ValueError, OSError, pd.errors.ParserError) as error:
        raise SystemExit(f"Error: {error}") from None


if __name__ == "__main__":
    main()
