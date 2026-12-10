"""
Average XYZ measurements across repetitions.

Expected input columns:
    rep, id, r, g, b, X, Y, Z

Output columns:
    rep, id, r, g, b, X, Y, Z

For each color ID, X, Y, and Z are averaged across all reps.
"""

from pathlib import Path
import argparse
import pandas as pd


def average_xyz_reps(input_file, output_file):
    """
    Average XYZ values across all reps for each color ID.
    """

    input_path = Path(input_file)
    output_path = Path(output_file)

    # --------------------------------------------------------
    # Read input CSV
    # --------------------------------------------------------

    df = pd.read_csv(input_path)

    # Clean whitespace from headers
    df.columns = [
        str(col).strip()
        for col in df.columns
    ]

    # --------------------------------------------------------
    # Check required columns
    # --------------------------------------------------------

    required = {
        "rep",
        "id",
        "r",
        "g",
        "b",
        "X",
        "Y",
        "Z",
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Input file is missing columns: {sorted(missing)}"
        )

    # --------------------------------------------------------
    # Make sure XYZ columns are numeric
    # --------------------------------------------------------

    for col in ["X", "Y", "Z"]:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce",
        )

    # Remove rows with invalid XYZ measurements
    df = df.dropna(
        subset=["X", "Y", "Z"]
    )

    # --------------------------------------------------------
    # Remove values marked as invalid (-1)
    # --------------------------------------------------------

    df = df[
        (df["X"] >= 0) &
        (df["Y"] >= 0) &
        (df["Z"] >= 0)
    ].copy()

    # --------------------------------------------------------
    # Average all reps for each ID
    #
    # r, g, b should normally be identical across reps,
    # so we retain the first value.
    # --------------------------------------------------------

    averaged = (
        df.groupby(
            "id",
            as_index=False,
            sort=False,
        )
        .agg({
            "r": "first",
            "g": "first",
            "b": "first",
            "X": "mean",
            "Y": "mean",
            "Z": "mean",
        })
    )

    # --------------------------------------------------------
    # Add rep column back so output has same headers
    # --------------------------------------------------------

    averaged.insert(
        0,
        "rep",
        "average",
    )

    # Make sure columns are in the original order
    averaged = averaged[
        [
            "rep",
            "id",
            "r",
            "g",
            "b",
            "X",
            "Y",
            "Z",
        ]
    ]

    # --------------------------------------------------------
    # Save output
    # --------------------------------------------------------

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    averaged.to_csv(
        output_path,
        index=False,
    )

    print()
    print("Averaged XYZ values:")
    print()
    print(averaged.to_string(index=False))

    print()
    print("Saved to:")
    print(output_path.resolve())
    print()

    return averaged


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Average XYZ values across repetitions "
            "for each color ID."
        )
    )

    parser.add_argument(
        "input_file",
        help="Input XYZ CSV file.",
    )

    parser.add_argument(
        "output_file",
        help="Output averaged XYZ CSV file.",
    )

    args = parser.parse_args()

    average_xyz_reps(
        args.input_file,
        args.output_file,
    )


if __name__ == "__main__":
    main()