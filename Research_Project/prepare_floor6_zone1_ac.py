import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

# ======= Load the cleaned hourly data for floor 6 ==========
df = pd.read_csv("data/clean/floor6_hourly.csv", parse_dates=True, index_col=0)

print("Loaded Floor 6 hourly data:", df.shape)

# ======= Identify Zone 1 AC column ==========
# AC columns usually look like: z1_AC1, z1_AC2, etc.
zone_ac_cols = [col for col in df.columns if col.lower().startswith("z1_ac")]

if len(zone_ac_cols) == 0:
    raise ValueError("No AC columns found for Zone 1. Check column names!")
else:
    print("Zone 1 AC columns:", zone_ac_cols)

# For simplicity, sum all AC units in zone
df["AC_energy"] = df[zone_ac_cols].sum(axis=1)

# ======= Sensor features (adjust names based on your CSV) =======
# Usually columns: temp (degC), RH%, lux
sensor_cols = []
for c in df.columns:
    cl = c.lower()
    if "temp" in cl or "degc" in cl:
        sensor_cols.append(c)
    if "rh" in cl:  # humidity
        sensor_cols.append(c)
    if "lux" in cl:  # light level
        sensor_cols.append(c)

print("Sensor features:", sensor_cols)

# ======= TIME FEATURES =======
df["hour"] = df.index.hour
df["dayofweek"] = df.index.dayofweek  # Monday=0 ... Sunday=6

# One-hot encode hour and day of week
df = pd.get_dummies(df, columns=["hour", "dayofweek"], drop_first=False)

# ======= Final feature set ==========
feature_cols = sensor_cols + [col for col in df.columns if col.startswith("hour_")] + \
               [col for col in df.columns if col.startswith("dayofweek_")]

X = df[feature_cols]
y = df["AC_energy"]

print("Final feature matrix shape:", X.shape)
print("Target shape:", y.shape)

# ======= Train/Test Split ==========
# Following the research paper:
# Jan–Nov → training
# December → testing
df["Month"] = df.index.month

X_train = X[df["Month"] <= 11]
X_test  = X[df["Month"] == 12]
y_train = y[df["Month"] <= 11]
y_test  = y[df["Month"] == 12]

print("Training rows:", len(X_train))
print("Testing rows :", len(X_test))

# ======= Scaling ==========
scaler = MinMaxScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

# Save for next step
pd.DataFrame(X_train_scaled).to_csv("data/clean/X_train_floor6_zone1_ac.csv", index=False)
pd.DataFrame(X_test_scaled).to_csv("data/clean/X_test_floor6_zone1_ac.csv", index=False)
y_train.to_csv("data/clean/y_train_floor6_zone1_ac.csv", index=False)
y_test.to_csv("data/clean/y_test_floor6_zone1_ac.csv", index=False)

print("\nFeature engineering complete!")
print("Saved processed files for KNN training.")
