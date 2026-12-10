from __future__ import annotations

import sys
import csv
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from starter_code.load_data import load_split
from starter_code.evaluate_validation import evaluate_predictions
from starter_code.create_submission import build_submission

"""Persistence baseline: repeat the last observed speed across all 12 horizons."""

def run_persistence_baseline():

    #Load in validation data
    val = load_split("validation")
    X = val["X"]
    Y = val["Y"]
    mask = val["valid_mask"]
    forecast_horizon = Y.shape[1]

    #Persistence Model: repeat last observed time step, -1, across all future horizons
    last_observed = X[:, [-1], :]
    val_pred = np.repeat(last_observed, forecast_horizon, axis=1)

    #Evaluate overall validation performance (this prints MAE, RMSE, MAPE)
    print("\nValidation performance:")
    evaluate_predictions(val_pred)

    #Calculate horizon-horizon metrics 5 to 60 minutes for report
    rows = []
    for h in range(forecast_horizon):
        pred_h = val_pred[:, h, :]
        true_h = Y[:, h, :]
        
        #next two lines was, mask_h = mask but changed so it conditionally slices horizon and filter out non inf
        #its not really relevant, so the current numbers are unaffected so mask_h = mask can always be placed back
        mask_h = mask[:, h,:] if mask.ndim == 3 else mask  
        valid = mask_h & np.isfinite(true_h)

        error = (pred_h - true_h)[valid]
        mae = np.mean(np.abs(error))
        rmse = np.sqrt(np.mean(error ** 2))
        rows.append((h + 1, (h + 1) * 5, mae, rmse))

    #Save horizon metrics to results folder
    results = Path(__file__).resolve().parent.parent / "results"
    results.mkdir(exist_ok=True)
    
    csv_path = results / "persistence_horizons.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["horizon", "minutes_ahead", "MAE_mph", "RMSE_mph"])
        writer.writerows(rows)
    print(f"Wrote horizon metrics to {csv_path}")

    #Generate the MAE trend plot
    minutes = [row[1] for row in rows]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(minutes, [row[2] for row in rows], marker="o")
    ax.set(xlabel="Minutes ahead", ylabel="Validation MAE (mph)", xticks=minutes)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    
    plot_path = results / "persistence_mae.png"
    fig.savefig(plot_path, dpi=180)
    plt.close(fig)
    print(f"Saved plot to {plot_path}")

    #test prediction generatipn and written to submission file using the sample_submission.csv
    test = load_split("test_features")
    test_pred = np.repeat(test["X"][:, [-1], :], forecast_horizon, axis=1)
    
    build_submission(test_pred, out_path="baseline_0_persistence_submission.csv")
    print("Wrote submission to baseline_0_persistence_submission.csv")

if __name__ == "__main__":
    run_persistence_baseline()