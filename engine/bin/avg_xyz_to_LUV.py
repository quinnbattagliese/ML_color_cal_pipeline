"""
Convert XYZ values to CIE L*u*v* using a supplied white point.

Expected input CSV columns:
    rep, id, r, g, b, X, Y, Z

The script only uses:
    X, Y, Z

Output CSV:
    No headers.

    Column 1 = L*
    Column 2 = u*
    Column 3 = v*

Each row is one color.
"""

from pathlib import Path
import argparse

import numpy as np
import pandas as pd


def xyz_to_luv(X, Y, Z, Xn, Yn, Zn):
    """
    Convert CIE XYZ to CIE L*u*v*.

    X, Y, Z:
        Sample tristimulus values.

    Xn, Yn, Zn:
        White-point tristimulus values.

    IMPORTANT:
        Sample XYZ and white-point XYZ must use the same scale.
        For example, if sample Y values are around 0-100,
        Yn should also be around 100.
    """

    # --------------------------------------------------------
    # White point u'n and v'n
    # --------------------------------------------------------

    white_denominator = Xn + 15 * Yn + 3 * Zn

    if white_denominator == 0:
        raise ValueError(
            "Invalid white point: Xn + 15Yn + 3Zn equals zero."
        )

    u_n_prime = 4 * Xn / white_denominator
    v_n_prime = 9 * Yn / white_denominator


    # --------------------------------------------------------
    # Sample u' and v'
    # --------------------------------------------------------

    denominator = X + 15 * Y + 3 * Z

    if denominator == 0:
        u_prime = 0.0
        v_prime = 0.0
    else:
        u_prime = 4 * X / denominator
        v_prime = 9 * Y / denominator


    # --------------------------------------------------------
    # Calculate L*
    # --------------------------------------------------------

    yr = Y / Yn

    epsilon = 216 / 24389
    kappa = 24389 / 27

    if yr > epsilon:
        L = 116 * np.cbrt(yr) - 16
    else:
        L = kappa * yr


    # --------------------------------------------------------
    # Calculate u* and v*
    # --------------------------------------------------------

    U = 13 * L * (u_prime - u_n_prime)
    V = 13 * L * (v_prime - v_n_prime)

    return L, U, V


def convert_xyz_csv_to_luv(
    input_file,
    output_file,
    white_x,
    white_y,
    white_z,
):
    """
    Convert all XYZ rows in a CSV to CIE L*u*v*.
    """

    input_path = Path(input_file)
    output_path = Path(output_file)

    # --------------------------------------------------------
    # Read XYZ CSV
    # --------------------------------------------------------

    df = pd.read_csv(input_path)

    # Strip whitespace from column names
    df.columns = [
        str(col).strip()
        for col in df.columns
    ]


    # --------------------------------------------------------
    # Check required columns
    # --------------------------------------------------------

    required = {"X", "Y", "Z"}

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Input file is missing columns: {sorted(missing)}"
        )


    # --------------------------------------------------------
    # Make XYZ numeric
    # --------------------------------------------------------

    for col in ["X", "Y", "Z"]:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce",
        )


    # Remove invalid rows
    df = df.dropna(
        subset=["X", "Y", "Z"]
    )


    # --------------------------------------------------------
    # Convert each row
    # --------------------------------------------------------

    luv_values = []

    for _, row in df.iterrows():

        X = float(row["X"])
        Y = float(row["Y"])
        Z = float(row["Z"])

        L, U, V = xyz_to_luv(
            X,
            Y,
            Z,
            white_x,
            white_y,
            white_z,
        )

        luv_values.append(
            [L, U, V]
        )


    # --------------------------------------------------------
    # Create output dataframe
    # --------------------------------------------------------

    luv_df = pd.DataFrame(
        luv_values,
        columns=["L", "U", "V"],
    )


    # --------------------------------------------------------
    # Save WITHOUT column headers
    # --------------------------------------------------------

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    luv_df.to_csv(
        output_path,
        index=False,
        header=False,
    )


    # --------------------------------------------------------
    # Display results
    # --------------------------------------------------------

    print()
    print("White point:")
    print(
        f"Xn = {white_x}, "
        f"Yn = {white_y}, "
        f"Zn = {white_z}"
    )

    print()
    print("Converted CIE L*u*v* values:")
    print()

    print(
        luv_df.to_string(
            index=False,
            header=False,
        )
    )

    print()
    print("Saved to:")
    print(output_path.resolve())
    print()

    return luv_df


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Convert an XYZ CSV to CIE L*u*v* "
            "using a supplied XYZ white point."
        )
    )

    parser.add_argument(
        "input_file",
        help="Input XYZ CSV file.",
    )

    parser.add_argument(
        "output_file",
        help="Output LUV CSV file.",
    )

    parser.add_argument(
        "--white",
        nargs=3,
        type=float,
        required=True,
        metavar=("Xn", "Yn", "Zn"),
        help=(
            "White point as Xn Yn Zn. "
            "Must use the same XYZ scale as the input measurements."
        ),
    )

    args = parser.parse_args()

    Xn, Yn, Zn = args.white

    convert_xyz_csv_to_luv(
        input_file=args.input_file,
        output_file=args.output_file,
        white_x=Xn,
        white_y=Yn,
        white_z=Zn,
    )


if __name__ == "__main__":
    main()