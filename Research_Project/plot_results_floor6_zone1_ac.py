# plot_results_floor6_zone1_ac.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_percentage_error

PRED_PATH = "data/clean/predictions_floor6_zone1_ac_fixed.csv"

df = pd.read_csv(PRED_PATH, index_col=0, parse_dates=True)
print("Loaded predictions:", df.shape)

# Basic metrics
actual = df["Actual"].values
pred   = df["Predicted"].values

mape = mean_absolute_percentage_error(actual, pred) * 100
rel_err = abs(actual.sum() - pred.sum()) / actual.sum() * 100

print(f"MAPE (from saved preds): {mape:.2f}%")
print(f"Relative error (total): {rel_err:.2f}%")
print("\nFirst 10 rows:")
print(df.head(10))

# ---------- Scatter plot: Actual vs Predicted ----------
plt.figure(figsize=(6,6))
plt.scatter(actual, pred, s=8, alpha=0.6)
mx = max(max(actual), max(pred))
plt.plot([0, mx], [0, mx], linestyle='-', linewidth=1.5)  # solid reference y=x line
plt.xlabel("Actual AC energy (kWh)")
plt.ylabel("Predicted AC energy (kWh)")
plt.title("Actual vs Predicted — Floor6 Zone1 AC")
plt.grid(alpha=0.2)
plt.tight_layout()
plt.savefig("plots/actual_vs_predicted_floor6_zone1_ac.png")
print("Saved plot: plots/actual_vs_predicted_floor6_zone1_ac.png")
plt.show()

# ---------- Time series plot ----------
plt.figure(figsize=(12,4))
plt.plot(df.index, df["Actual"], label="Actual", linewidth=1)
plt.plot(df.index, df["Predicted"], label="Predicted", linewidth=1)
plt.legend()
plt.xlabel("Datetime")
plt.ylabel("AC energy (kWh)")
plt.title("Time series — Actual vs Predicted (December)")
plt.tight_layout()
plt.savefig("plots/time_series_floor6_zone1_ac.png")
print("Saved plot: plots/time_series_floor6_zone1_ac.png")
plt.show()

# ---------- Aggregated totals by day ----------
df_daily = df.resample('D').sum()
plt.figure(figsize=(10,4))
df_daily["Actual"].plot(kind='bar', label='Actual', alpha=0.7)
df_daily["Predicted"].plot(kind='bar', label='Predicted', alpha=0.5)
plt.legend()
plt.xlabel("Date")
plt.ylabel("Daily total AC energy (kWh)")
plt.title("Daily totals — Actual vs Predicted (December)")
plt.tight_layout()
plt.savefig("plots/daily_totals_floor6_zone1_ac.png")
print("Saved plot: plots/daily_totals_floor6_zone1_ac.png")
plt.show()
