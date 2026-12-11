import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from starter_code.load_data import load_split

val = load_split("validation")
actual_speeds = val["Y"]
lstm_predictions = np.load("outputs/lstm_time_val_preds.npy")
valid = val["valid_mask"][:, None, :] & np.isfinite(actual_speeds)
errors = np.abs(lstm_predictions - actual_speeds)
hours = np.zeros((len(actual_speeds), 12, 1))
for sample in range(len(actual_speeds)):
    for step in range(12):
        time = pd.Timestamp(val["timestamps"][sample]) + pd.Timedelta(minutes=5 * (step + 1))
        hours[sample, step, 0] = time.hour
        
groups = {
    "Night": hours < 6,
    "Morning": (hours >= 6) & (hours < 10),
    "Midday": (hours >= 10) & (hours < 15),
    "Late day": (hours >= 15) & (hours < 19),
    "Evening": hours >= 19,
    "Traffic": actual_speeds < 40,
    "Mild Traffic": (actual_speeds >= 40) & (actual_speeds < 60),
    "No Traffic": actual_speeds >= 60,}
rows = []
for group_name, in_group in groups.items():
    group_mae = errors[in_group & valid].mean()
    rows.append([group_name, round(group_mae, 2)])

table = pd.DataFrame(rows, columns=["group", "MAE_mph"])
table.to_csv("results/LSTM_time_error_analysis.csv", index=False)
print(table)
