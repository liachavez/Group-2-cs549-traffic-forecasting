"""
Deep Learning Model: Long Short Term Memory 
Install : pip install torch
Run: python deepLM/LSTM.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from starter_code.load_data import load_split  # noqa: E402
from starter_code.evaluate_validation import evaluate_predictions  # noqa: E402
from starter_code.create_submission import build_submission  # noqa: E402

"""
Function to define the LSTM Model
Parameters:
input_size -> [samples, timesteps, sensors] 
hidden_size -> Num of hidden units in the LSTM  
num_layers -> Num of stacked LSTM layers 
output_size -> [samples, timesteps, sensors] 
"""
class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size):
        super(LSTMModel, self).__init__()

        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.lstm = nn.LSTM(
             input_size,
             hidden_size, 
             num_layers, 
             batch_first=True
        )

        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x): # Forward pass
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])

        # Reshape predictions
        out = out.view(-1, 12, 207)
        return out

"""
Function to make the LSTM model 
input_size -> 207 
hidden_size -> ?
num_layers -> ?
output_size -> 207 
"""
def make_model(input_size: int, hidden_size: int, num_layers: int, output_size: int) -> LSTMModel:
     
     return LSTMModel(input_size, hidden_size, num_layers, output_size)

"""
Function to train model 
"""
def train_model(model: LSTMModel, X_train: torch.Tensor, y_train: torch.Tensor, train_mask: torch.Tensor, num_epochs: int) -> LSTMModel:

     model.train() 

     dataset = TensorDataset(X_train, y_train, train_mask)

     train_loader = DataLoader(dataset, batch_size=32, shuffle=True) # Create batches

     optimizer = optim.Adam(model.parameters(), lr=1e-3)
     loss_fn = nn.L1Loss(reduction='none') # Define loss function 

     for epoch in range(num_epochs):

          total_loss = 0.0
          n_batches = 0 

          for X_batch, y_batch, mask_batch in train_loader: 
            finite = torch.isfinite(y_batch)
            mask = mask_batch.unsqueeze(1).expand_as(y_batch) & finite

            if mask.sum() == 0: # Avoid mean() of an empty tensor 
                continue

            y_clean = torch.where(finite, y_batch, torch.zeros_like(y_batch))

            predictions = model(X_batch)

            loss = loss_fn(predictions,y_clean)[mask].mean() # Calculate loss

            optimizer.zero_grad() # Zero gradients 
            loss.backward() # Backpropagation
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step() # Update model parameters

            total_loss += loss.item()
            n_batches += 1

          avg_loss = total_loss / max(n_batches, 1) 
          print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {avg_loss:.4f}')

     return model 

"""
Function to fill in missing values with sensor averages
"""
def missing_values(X_train, X_test, X_val):

     # Calculate the average speed for each sensor using training data
     sensor_means = torch.nanmean(X_train, dim=(0, 1))

     # Calculate overall average as fallback
     mean = torch.nanmean(X_train)

     # Handle sensors with no valid training readings
     sensor_means = torch.where(
          torch.isfinite(sensor_means),
          sensor_means,
          mean
     )

     # Replace missing values with sensor averages
     X_train = torch.where(
          torch.isfinite(X_train),
          X_train,
          sensor_means.view(1, 1, -1)
     )

     X_test = torch.where(
          torch.isfinite(X_test),
          X_test,
          sensor_means.view(1, 1, -1)
     )

     X_val = torch.where(
          torch.isfinite(X_val),
          X_val,
          sensor_means.view(1, 1, -1)
     )

     return X_train, X_test, X_val


def main() -> None:
        print("Deep Learning Model: Long Short Term Memory\n")

        train = load_split("train") # Load train, val, and test data
        val = load_split("validation")
        test = load_split("test_features")

        X_train = torch.tensor(train['X'], dtype=torch.float32)
        y_train = torch.tensor(train['Y'], dtype=torch.float32)

        X_val = torch.tensor(val['X'], dtype=torch.float32)
        y_val = torch.tensor(val['Y'], dtype=torch.float32)

        X_test = torch.tensor(test['X'], dtype=torch.float32)

        train_mask = torch.tensor(train['valid_mask'], dtype=torch.bool)

        # Prepare missing input values 
        X_train, X_test, X_val = missing_values(X_train, X_test, X_val)

        # Normalize 
        mean = X_train.mean()
        std = X_train.std() 

        X_train = (X_train - mean) / std
        X_val = (X_val - mean) / std 
        X_test = (X_test - mean) / std

        # Targets: Only use finite values 
        y_finite = y_train[torch.isfinite(y_train)]
        y_mean, y_std = y_finite.mean(), y_finite.std() 
        y_train = (y_train - y_mean) / y_std 

        #lstm_model = make_model(207,64,2,2484) # Create Model 

        preds, test_preds = [], []
        for seed in range(5):
            torch.manual_seed(seed)
            model = make_model(207, 64, 2, 2484)
            model = train_model(model, X_train, y_train, train_mask, 50)
            model.eval()
            with torch.no_grad():
                p = model(X_val) * y_std + y_mean
                pt = model(X_test) * y_std + y_mean
            preds.append(p.cpu().numpy())
            test_preds.append(pt.cpu().numpy())

        pred = np.median(np.stack(preds), axis=0)
        pred_test = np.median(np.stack(test_preds), axis=0)

        print("Predictions:", pred.shape)
        print("Actual values (Y) shape:", y_val.shape)

        print("\nValidation performance:")
        evaluate_predictions(pred)

        build_submission(pred_test, out_path="submission_old.csv")

if __name__ == "__main__":
    main()
    