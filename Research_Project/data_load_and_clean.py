# data_load_and_clean.py
import os
import pandas as pd

# ========== CONFIG ==========
RAW_DIR = "data/raw"        # change if your CSVs are stored elsewhere
CLEAN_DIR = "data/clean"    # where we will save hourly cleaned CSVs
os.makedirs(CLEAN_DIR, exist_ok=True)

# Helper to find CSV files in RAW_DIR
csv_files = [f for f in os.listdir(RAW_DIR) if f.lower().endswith(".csv")]
print("Found CSV files:", csv_files)

def load_and_inspect(path, nrows=5):
    print("\n--- Loading:", path)
    df = pd.read_csv(path, nrows=nrows+0)  # read a portion if file huge; you can remove nrows parameter
    print("Columns:", df.columns.tolist())
    print("Shape (sample):", df.shape)
    display_head = df.head(nrows)
    print(display_head.to_string(index=False))
    return df

# If you just want to inspect a single file quickly:
if len(csv_files) == 0:
    raise SystemExit("No CSV files found in " + RAW_DIR)

# --------- PROCESS ALL FILES: parse datetime, resample hourly, save cleaned -----------
for fname in csv_files:
    fpath = os.path.join(RAW_DIR, fname)
    print("\nProcessing file:", fname)

    # load with parsing first column as datetime (adjust 'Date' if your column name differs)
    # If Date column is named differently, change 'Date' below to the actual name
    df = pd.read_csv(fpath)

    # 1) Identify the datetime column name (common names: Date, Timestamp, datetime)
    possible_dt = [c for c in df.columns if c.lower() in ("date","timestamp","time","datetime")]
    if not possible_dt:
        # If none found, try first column
        dt_col = df.columns[0]
        print("No common datetime column name found. Using first column:", dt_col)
    else:
        dt_col = possible_dt[0]
        print("Using datetime column:", dt_col)

    # 2) Convert to datetime
    df[dt_col] = pd.to_datetime(df[dt_col], errors='coerce')
    n_null_dt = df[dt_col].isna().sum()
    print(f"Datetime parse: {len(df)} rows, {n_null_dt} parse-fail rows")

    # drop rows that failed datetime parsing
    df = df.dropna(subset=[dt_col]).copy()

    # 3) Set index
    df.set_index(dt_col, inplace=True)

    # 4) Check missing values per column (absolute and percent)
    miss_count = df.isna().sum()
    miss_pct = 100 * miss_count / len(df)
    miss_df = pd.DataFrame({"missing_count": miss_count, "missing_pct": miss_pct})
    print("Missing values (top 10):")
    print(miss_df.sort_values("missing_pct", ascending=False).head(10).to_string())

    # 5) Resample to hourly average (paper used hourly)
    hourly = df.resample("H").mean()

    # 6) After resampling, check how many hours missing (paper expects up to 8760 hourly rows for a year)
    expected_hours = 8760
    actual_hours = len(hourly)
    print(f"Hourly rows: {actual_hours}, expected (full year) ≈ {expected_hours}")

    # 7) Optionally drop hours with all-NaN (or you can impute later)
    hourly_clean = hourly.dropna(how="all").copy()

    # 8) Save cleaned hourly CSV
    save_path = os.path.join(CLEAN_DIR, fname.replace(".csv", "_hourly.csv"))
    hourly_clean.to_csv(save_path, index=True)
    print("Saved cleaned hourly file to:", save_path)

print("\nAll files processed and saved to", CLEAN_DIR)
