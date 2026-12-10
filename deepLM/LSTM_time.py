import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from starter_code.load_data import load_split
from starter_code.evaluate_validation import evaluate_predictions
from starter_code.create_submission import build_submission
from deepLM.LSTM import make_model, train_model, missing_values


def get_time_features(timestamps):
    n = len(timestamps)
    feats = np.zeros((n, 12, 3))

    for i in range(n):
        last_time = pd.Timestamp(timestamps[i])
        for t in range(12):
            time = last_time - pd.Timedelta(minutes=5 * (11 - t))
            minutes = time.hour * 60 + time.minute

            feats[i, t, 0] = np.sin(2 * np.pi * minutes / 1440)
            feats[i, t, 1] = np.cos(2 * np.pi * minutes / 1440)

            if time.dayofweek >= 5:
                feats[i, t, 2] = 1

    return torch.tensor(feats, dtype=torch.float32)


def mae_per_horizon(preds, y, valid_mask):
    maes = []
    for h in range(12):
        mask = valid_mask & np.isfinite(y[:, h, :])
        errors = np.abs(preds[:, h, :] - y[:, h, :])
        maes.append(errors[mask].mean())
    return maes


def run_lstm(train, val, test):
    X_train = torch.tensor(train["X"], dtype=torch.float32)
    y_train = torch.tensor(train["Y"], dtype=torch.float32)
    X_val = torch.tensor(val["X"], dtype=torch.float32)
    X_test = torch.tensor(test["X"], dtype=torch.float32)
    train_mask = torch.tensor(train["valid_mask"], dtype=torch.bool)

    X_train, X_test, X_val = missing_values(X_train, X_test, X_val)

    mean = X_train.mean()
    std = X_train.std()
    X_train = (X_train - mean) / std
    X_val = (X_val - mean) / std
    X_test = (X_test - mean) / std

    X_train = torch.cat([X_train, get_time_features(train["timestamps"])], dim=2)
    X_val = torch.cat([X_val, get_time_features(val["timestamps"])], dim=2)
    X_test = torch.cat([X_test, get_time_features(test["timestamps"])], dim=2)

    y_finite = y_train[torch.isfinite(y_train)]
    y_mean = y_finite.mean()
    y_std = y_finite.std()
    y_train = (y_train - y_mean) / y_std

    num_features = X_train.shape[2]
    val_preds = []
    test_preds = []

    for seed in range(5):
        torch.manual_seed(seed)
        model = make_model(num_features, 64, 2, 2484)
        model = train_model(model, X_train, y_train, train_mask, 50)

        model.eval()
        with torch.no_grad():
            val_pred = model(X_val) * y_std + y_mean
            test_pred = model(X_test) * y_std + y_mean

        val_preds.append(val_pred.numpy())
        test_preds.append(test_pred.numpy())

    val_pred = np.median(np.array(val_preds), axis=0)
    test_pred = np.median(np.array(test_preds), axis=0)

    val_pred = np.clip(val_pred, 0, 100)
    test_pred = np.clip(test_pred, 0, 100)

    return val_pred, test_pred


def main():
    train = load_split("train")
    val = load_split("validation")
    test = load_split("test_features")

    val_preds, test_preds = run_lstm(train, val, test)

    evaluate_predictions(val_preds)

    maes = mae_per_horizon(val_preds, val["Y"], val["valid_mask"])
    for h in range(12):
        print((h + 1) * 5, "min:", round(maes[h], 3))

    out_dir = Path(__file__).resolve().parent.parent / "outputs"
    out_dir.mkdir(exist_ok=True)
    np.save(out_dir / "lstm_time_val_preds.npy", val_preds)

    build_submission(test_preds, out_path="submission_lstm_time.csv")


if __name__ == "__main__":
    main()
