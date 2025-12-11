# quick_checks.py
import pandas as pd
df = pd.read_csv("data/clean/floor1_hourly.csv", index_col=0, parse_dates=True)
print(df.head())
print("Columns:", df.columns.tolist())
print("Total hourly rows:", len(df))
print("Nulls per column:\n", df.isna().sum())
