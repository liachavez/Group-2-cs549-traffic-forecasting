
#!/usr/bin/env python3

# importing annotations
from __future__ import annotations
import sys

# importing metrics to evaluate the model performance (particularly MAE)
from sklearn.metrics import mean_absolute_error, mean_squared_error
import csv

# importing library for plotting model metrics
import matplotlib.pyplot as plt

# importing the Path to handle file paths (lots of pathing to paths)
from pathlib import Path

# importing library for complex computations
import numpy as np

# importing the RandomForestRegressor to handle continuous numerical values
# note: RandomForestClassifier is NOT used because that concerns categorical / binary classification
from sklearn.ensemble import RandomForestRegressor

# acquiring our path to the starter code folder so we can import our helper functions
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from starter_code.load_data import load_split  # noqa: E402
from starter_code.evaluate_validation import evaluate_predictions  # noqa: E402 
from starter_code.create_submission import build_submission  # noqa: E402


# helper function to impute ("replace" or "fill in") invalid input features within the training data
# in this context, "invalid input features" can mean "NaN" or "inf" values
def impute_inputs(
    X: np.ndarray,
    medians: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Impute invalid input features using training medians and add missingness indicators."""
    # identifying the invalid input features within the training data
    missing = ~np.isfinite(X)

    # "if no medians are provided, compute the medians for each feature in the training data"
    if medians is None:
        medians = np.zeros(X.shape[1], dtype=np.float64)

        for j in range(X.shape[1]):
            valid_values = X[~missing[:, j], j]

            if len(valid_values) > 0:
                medians[j] = np.median(valid_values)

    # assumes that the medians are provided, so replace the invalid input features with the corresponding median values for each feature
    X_imputed = np.where(missing, medians, X)
    # adding a new feature to the training data that indicates whether each input feature was originally missing or not
    X_imputed = np.concatenate(
        [X_imputed, missing.astype(np.float32)],
        axis=1
    )

    return X_imputed, medians


# main()
def main() -> None:
    train = load_split("train")
    # unpacking the training data into features, labels, & the validation mask
    X_train_raw, Y_train_raw, train_mask = train["X"], train["Y"], train["valid_mask"]

    # flattening the inputs for the RF model
    X_train_flat = X_train_raw.reshape(X_train_raw.shape[0], -1)
    X_train, train_medians = impute_inputs(X_train_flat)

    # initiailizing the RF model
    print(f"Training data shapes: X_train: {X_train.shape}, Y_train: {Y_train_raw.shape}")

    # initializing the base RF model
    print("Training RF models...")

    # will eventually hold the trained models for each sensor
    models = []

    # defining the # of sensors & the forecast_horizon, or how many time steps ahead we want to predict
    num_sensors = X_train_raw.shape[2]
    forecast_horizon = Y_train_raw.shape[1]

    # converting the training mask to a boolean array for easier indexing
    # i.e., 0 is False, 1 is True
    train_mask = train_mask.astype(bool)

    for sensor in range(num_sensors):
        # filtering the good training samples for the current sensor (no invalid ones)
        valid_samples = (
            # selecting samples that are valid (i.e., no NaN or inf values) for the current sensor
            train_mask[:, sensor]
            & np.isfinite(Y_train_raw[:, :, sensor]).all(axis=1)
        )

        # filtering the training data for the current sensor
        X_sensor = X_train[valid_samples]
        Y_sensor = Y_train_raw[valid_samples, :, sensor]

        # "if the length of the training data for the current sensor is 0, raise an error"
        if len(X_sensor) == 0:
            raise ValueError(
                f"No valid training samples for sensor {sensor}."
            )

        # at each iteration, defining an RF (regressor) model
        rf = RandomForestRegressor(
            n_estimators=50,
            max_depth=12,
            min_samples_split=5,
            min_samples_leaf=2,
            max_features="sqrt",
            random_state=42,
            n_jobs=-1
        )

        # fitting the RF model to the training data for the current sensor
        rf.fit(X_sensor, Y_sensor)

        # appending the trained model to the list of models & displaying its progress
        models.append(rf)
        print(f"Trained sensor {sensor + 1}/{num_sensors}", flush=True)

    # loading the validation data & reshaping it for the RF model
    val = load_split("validation")
    X_val_flat = val["X"].reshape(val["X"].shape[0], -1)
    X_val, _ = impute_inputs(X_val_flat, medians=train_medians)

    # initializing an array to hold the predictions for the validation data
    val_preds = np.zeros(
        (len(X_val), forecast_horizon, num_sensors),
        dtype=np.float32
    )

    # for-loop that will iterate through each sensor & use the corresponding trained RF model to make predictions on the validation data
    for sensor, model in enumerate(models):
        val_preds[:, :, sensor] = model.predict(X_val)

    print("\nValidation results:")
    evaluate_predictions(val_preds)

    # unpacking the validation data into labels & the validation mask
    Y_val = val["Y"]
    val_mask = val["valid_mask"].astype(bool)

    # will store the results for each forecast_horizon
    rows = []

    # defining the path for the results folder & creating it if it doesn't exist
    results = Path(__file__).resolve().parent.parent / "results"
    results.mkdir(exist_ok=True)

    with (results / "random_forest_horizons.csv").open("w", newline="") as f:
        writer = csv.writer(f)

        writer.writerow(["horizon", "minutes_ahead", "MAE_mph", "RMSE_mph"])

        # iterating through our forecast horizons to calculate the MAE & RMSE values
        for h in range(forecast_horizon):
            valid = val_mask & np.isfinite(Y_val[:, h, :])

            y_true = Y_val[:, h, :][valid]
            y_pred = val_preds[:, h, :][valid]

            mae = mean_absolute_error(y_true, y_pred)
            rmse = np.sqrt(mean_squared_error(y_true, y_pred))

            # "if the forecasting horizon value is 0, still continue"
            if len(y_true) == 0:
                continue

            row = (h + 1, (h + 1) * 5, mae, rmse)
            rows.append(row)
            writer.writerow(row)

    minutes = [row[1] for row in rows]

    # plotting our results
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(minutes, [row[2] for row in rows], marker="o")
    ax.set(
        xlabel="Minutes ahead",
        ylabel="Validation MAE (mph)",
        xticks=minutes
    )
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(results / "random_forest_mae.png", dpi=180)
    plt.close(fig)

    test = load_split("test_features")
    X_test_flat = test["X"].reshape(test["X"].shape[0], -1)
    X_test, _ = impute_inputs(X_test_flat, medians=train_medians)

    test_preds = np.zeros(
        (len(X_test), forecast_horizon, num_sensors),
        dtype=np.float32
    )

    for sensor, model in enumerate(models):
        test_preds[:, :, sensor] = model.predict(X_test)

    # building our .csv submission file
    build_submission(test_preds, "baseline_4_random_forest.csv")
    print("Submission file created: baseline_4_random_forest.csv")


if __name__ == "__main__":
    main()
