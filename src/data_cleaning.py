from pathlib import Path
import numpy as np
import pandas as pd

IDENTIFIER_COLS = [
    "Flow ID",
    "Source IP",
    "Src IP",
    "Destination IP",
    "Dst IP",
    "Timestamp",
]


def clean_cicids_data(input_path: Path, output_path: Path, sample_size: int | None = 50000) -> pd.DataFrame:
    print(f"Loading raw data from: {input_path}")
    df = pd.read_csv(input_path, low_memory=False)
    print(f"Initial shape: {df.shape[0]:,} rows x {df.shape[1]} columns")

    # 1. Strip whitespace from column names
    df.columns = df.columns.str.strip()

    # 2. Drop IP, ID, timestamp, and unnamed columns
    cols_to_drop = [c for c in IDENTIFIER_COLS if c in df.columns]
    cols_to_drop += [c for c in df.columns if c.startswith("Unnamed:")]
    if cols_to_drop:
        df = df.drop(columns=cols_to_drop)
        print(f"Dropped identifier/unnamed columns: {cols_to_drop}")

    # 3. Replace +inf / -inf with NaN and drop missing rows
    df = df.replace([np.inf, -np.inf], np.nan)
    missing_rows = int(df.isna().any(axis=1).sum())
    df = df.dropna()
    print(f"Dropped {missing_rows:,} rows containing NaN or Infinity")

    # 4. Drop exact duplicate rows (prevents train/test leakage)
    dup_count = int(df.duplicated().sum())
    df = df.drop_duplicates()
    print(f"Dropped {dup_count:,} exact duplicate rows")

    # 5. Clean the target Label column
    if "Label" not in df.columns:
        raise ValueError("Expected a 'Label' column after stripping whitespace.")
    df["Label"] = (
        df["Label"]
        .astype(str)
        .str.strip()
        .str.replace(r"[^\x20-\x7E]+", "-", regex=True)
    )

    # 6. Drop constant (zero-variance) numeric columns
    feature_cols = [c for c in df.columns if c != "Label"]
    constant_cols = [c for c in feature_cols if df[c].nunique() <= 1]
    if constant_cols:
        df = df.drop(columns=constant_cols)
        print(f"Dropped {len(constant_cols)} constant (zero-variance) columns")

    # 7. Stratified dev sample (NO resampling/balancing before train/test split)
    if sample_size and len(df) > sample_size:
        frac = sample_size / len(df)
        parts = [
            group.sample(frac=frac, random_state=42)
            for _, group in df.groupby("Label")
        ]
        df = pd.concat(parts, ignore_index=True)
        print(f"Created stratified dev sample: {len(df):,} rows")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    print(f"\nFinal cleaned shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
    print("\nClass distribution (natural, no resampling):")
    print(df["Label"].value_counts())
    print(f"\nSaved cleaned data to: {output_path}")
    return df


if __name__ == "__main__":
    raw_files = sorted(Path("data/raw").glob("*.csv"))
    if not raw_files:
        raise FileNotFoundError("No CSV found in data/raw/. Upload a CICIDS2017 CSV there first.")

    clean_cicids_data(raw_files[0], Path("data/processed/cleaned_sample.csv"), sample_size=50000)
