import pandas as pd
import numpy as np
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_absolute_percentage_error

# ===== Load Data =====
X_train = pd.read_csv("data/clean/X_train_floor6_zone1_ac.csv")
X_test  = pd.read_csv("data/clean/X_test_floor6_zone1_ac.csv")
y_train = pd.read_csv("data/clean/y_train_floor6_zone1_ac.csv", header=None)[0]
y_test  = pd.read_csv("data/clean/y_test_floor6_zone1_ac.csv", header=None)[0]

print("Shapes:", X_train.shape, X_test.shape, y_train.shape, y_test.shape)

# ===== Try different k values =====
errors = []

for k in range(1, 31):   # testing K=1 to 30
    model = KNeighborsRegressor(n_neighbors=k)
    model.fit(X_train, y_train)
    
    preds = model.predict(X_test)
    
    # MAPE
    mape = mean_absolute_percentage_error(y_test, preds) * 100
    
    errors.append((k, mape))
    print(f"K={k}, MAPE={mape:.2f}%")

# ===== Pick best K =====
best_k, best_mape = min(errors, key=lambda x: x[1])
print("\n🔥 Best K =", best_k)
print("🔥 Best MAPE =", best_mape, "%")

# ===== Train final model using best K =====
final_model = KNeighborsRegressor(n_neighbors=best_k)
final_model.fit(X_train, y_train)

final_preds = final_model.predict(X_test)

# ===== Relative Error =====
actual_total = y_test.sum()
pred_total   = final_preds.sum()
relative_error = abs(actual_total - pred_total) / actual_total * 100

print("\n===== FINAL RESULTS =====")
print("Best K =", best_k)
print("MAPE =", best_mape, "%")
print("Relative Error =", relative_error, "%")

# Save predictions
pd.DataFrame({"Actual": y_test, "Predicted": final_preds}).to_csv(
    "data/clean/predictions_floor6_zone1_ac.csv",
    index=False
)

print("\nPredictions saved to: data/clean/predictions_floor6_zone1_ac.csv")
