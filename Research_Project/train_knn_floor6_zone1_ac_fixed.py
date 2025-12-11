# train_knn_floor6_zone1_ac_fixed.py
import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_absolute_percentage_error

# -------- Load original cleaned hourly CSV (rebuild features to ensure alignment) ----------
df = pd.read_csv("data/clean/floor6_hourly.csv", index_col=0, parse_dates=True)
print("Loaded floor6_hourly:", df.shape)

# -------- Build target: Zone1 AC (sum if multiple) ----------
zone_ac_cols = [c for c in df.columns if c.lower().startswith("z1_ac")]
if len(zone_ac_cols) == 0:
    raise SystemExit("No Zone1 AC columns found. Columns: " + ", ".join(df.columns))
df["AC_energy"] = df[zone_ac_cols].sum(axis=1)

# -------- Sensor features detection (same heuristic as before) ----------
sensor_cols = []
for c in df.columns:
    cl = c.lower()
    if ("temp" in cl) or ("degc" in cl):
        sensor_cols.append(c)
    if "rh" in cl:
        sensor_cols.append(c)
    if "lux" in cl:
        sensor_cols.append(c)

sensor_cols = list(dict.fromkeys(sensor_cols))  # remove duplicates preserving order
print("Sensor cols:", sensor_cols)

# -------- Time features ----------
df["hour"] = df.index.hour
df["dayofweek"] = df.index.dayofweek

# One-hot encode hour and dayofweek
df = pd.get_dummies(df, columns=["hour", "dayofweek"], drop_first=False)

# -------- Feature matrix and target ----------
feature_cols = sensor_cols + [c for c in df.columns if c.startswith("hour_")] + [c for c in df.columns if c.startswith("dayofweek_")]
X_all = df[feature_cols]
y_all = df["AC_energy"]

print("X_all shape:", X_all.shape, "y_all shape:", y_all.shape)

# -------- Train/Test split by month (Jan-Nov train, Dec test) ----------
months = df.index.month
train_mask = months <= 11
test_mask  = months == 12

X_train = X_all.loc[train_mask].copy()
X_test  = X_all.loc[test_mask].copy()
y_train = y_all.loc[train_mask].copy()
y_test  = y_all.loc[test_mask].copy()

print("Train rows:", X_train.shape[0], "Test rows:", X_test.shape[0])
# Confirm alignment
assert X_train.shape[0] == y_train.shape[0], "Training X/y length mismatch!"
assert X_test.shape[0] == y_test.shape[0], "Testing X/y length mismatch!"

# -------- Report NaNs before imputation ----------
print("\nNaNs in X_train (per col):", X_train.isna().sum().sum(), " total; X_test total NaNs:", X_test.isna().sum().sum())

# -------- Imputation (fit on train only) ----------
imputer = SimpleImputer(strategy="median")
X_train_imputed = pd.DataFrame(imputer.fit_transform(X_train), columns=X_train.columns, index=X_train.index)
X_test_imputed  = pd.DataFrame(imputer.transform(X_test), columns=X_test.columns, index=X_test.index)

print("NaNs after imputation -> train:", X_train_imputed.isna().sum().sum(), " test:", X_test_imputed.isna().sum().sum())

# -------- Scaling (fit on train only) ----------
scaler = MinMaxScaler()
X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train_imputed), columns=X_train_imputed.columns, index=X_train_imputed.index)
X_test_scaled  = pd.DataFrame(scaler.transform(X_test_imputed), columns=X_test_imputed.columns, index=X_test_imputed.index)

# -------- KNN loop -------------
errors = []
for k in range(1, 31):
    model = KNeighborsRegressor(n_neighbors=k)
    model.fit(X_train_scaled, y_train)
    preds = model.predict(X_test_scaled)
    mape = mean_absolute_percentage_error(y_test, preds) * 100
    errors.append((k, mape))
    print(f"K={k:2d}  MAPE={mape:6.2f}%")

best_k, best_mape = min(errors, key=lambda x: x[1])
print("\nBest K:", best_k, " Best MAPE:", f"{best_mape:.2f}%")

# -------- Final train with best_k ----------
final_model = KNeighborsRegressor(n_neighbors=best_k)
final_model.fit(X_train_scaled, y_train)
final_preds = final_model.predict(X_test_scaled)

# -------- Relative error (total predicted vs actual) ----------
actual_total = y_test.sum()
pred_total   = final_preds.sum()
relative_error = abs(actual_total - pred_total) / actual_total * 100
print("Actual total (test)   :", actual_total)
print("Predicted total (test):", pred_total)
print("Relative Error (%)    :", f"{relative_error:.2f}%")

# -------- Save predictions ----------
out = pd.DataFrame({"Actual": y_test.values, "Predicted": final_preds}, index=y_test.index)
out.to_csv("data/clean/predictions_floor6_zone1_ac_fixed.csv", index=True)
print("Saved predictions to data/clean/predictions_floor6_zone1_ac_fixed.csv")
