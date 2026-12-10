import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from starter_code.load_data import load_split

validation_data = load_split("validation")
validation_targets = validation_data["Y"]
validation_mask = validation_data["valid_mask"]
lstm_predictions = np.load("outputs/lstm_time_val_preds.npy")

minutes_ahead_list = []
mae_per_horizon = []
rmse_per_horizon = []

for horizon_index in range(12):
    horizon_predictions = lstm_predictions[:, horizon_index, :]
    horizon_targets = validation_targets[:, horizon_index, :]
    prediction_errors = horizon_predictions - horizon_targets
    valid_errors = prediction_errors[validation_mask]
    horizon_mae = np.mean(np.abs(valid_errors))
    horizon_rmse = np.sqrt(np.mean(valid_errors ** 2))
    minutes_ahead_list.append((horizon_index + 1) * 5)
    mae_per_horizon.append(horizon_mae)
    rmse_per_horizon.append(horizon_rmse)

lstm_results_table = pd.DataFrame({
    "horizon": range(1, 13),
    "minutes_ahead": minutes_ahead_list,
    "MAE_mph": mae_per_horizon,
    "RMSE_mph": rmse_per_horizon,
})
lstm_results_table.to_csv("results/LSTM_time_horizons.csv", index=False)
plt.figure(figsize=(7, 4))
plt.plot(minutes_ahead_list, mae_per_horizon, marker="o", label="LSTM + time of day")
plt.xlabel("Minutes ahead")
plt.ylabel("Validation MAE (mph)")
plt.xticks(minutes_ahead_list)
plt.grid(alpha=0.3)
plt.legend()
plt.savefig("results/LSTM_time_mae.png", dpi=180)

model_result_files = {
    "Persistence": "results/persistence_horizons.csv",
    "Historical Average": "results/historical_average_horizons.csv",
    "Linear Regression": "results/linear_regression_horizons.csv",
    "Random Forest": "results/random_forest_horizons.csv",
    "XGBoost": "results/XGboost_horizons.csv",
    "LSTM + time of day": "results/LSTM_time_horizons.csv",
}
plt.figure(figsize=(8, 4.5))
for model_name, result_file_path in model_result_files.items():
    if not Path(result_file_path).exists():
        continue
    model_results_table = pd.read_csv(result_file_path)
    plt.plot(
        model_results_table["minutes_ahead"],
        model_results_table["MAE_mph"],
        marker="o",
        label=model_name,
    )
plt.xlabel("Minutes ahead")
plt.ylabel("Validation MAE (mph)")
plt.xticks(minutes_ahead_list)
plt.grid(alpha=0.3)
plt.legend()
plt.savefig("results/all_models_mae.png", dpi=180)
