"""PyTorch training loop with validation-only checkpointing, LR scheduling, and early stopping."""

from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from ml.lstm_model import StockLSTM
from ml.preprocessing import PreparedSeries


class TrainingError(RuntimeError):
    """Raised when LSTM training fails or produces invalid losses."""


def train_lstm_model(
    prepared: PreparedSeries,
    *,
    epochs: int = 60,
    batch_size: int = 32,
    learning_rate: float = 0.001,
    hidden_size: int = 32,
    num_layers: int = 1,
    dropout: float = 0.2,
    weight_decay: float = 1e-4,
    patience: int = 12,
    seed: int = 42,
    device: str = "cpu",
) -> tuple[StockLSTM, dict[str, Any]]:
    """Train StockLSTM using ONLY the Validation split for checkpointing & early stopping.

    The Test split (``prepared.X_test``) is completely untouched during training.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    epochs = max(1, min(150, int(epochs)))
    batch_size = max(4, min(256, int(batch_size)))
    learning_rate = float(learning_rate)
    hidden_size = max(8, min(256, int(hidden_size)))
    num_layers = max(1, min(4, int(num_layers)))
    dropout = max(0.0, min(0.6, float(dropout)))
    patience = max(3, min(40, int(patience)))

    input_size = prepared.X_train.shape[2]
    X_train_t = torch.tensor(prepared.X_train, dtype=torch.float32)
    y_train_t = torch.tensor(prepared.y_train, dtype=torch.float32).unsqueeze(1)
    X_val_t = torch.tensor(prepared.X_val, dtype=torch.float32, device=device)
    y_val_t = torch.tensor(prepared.y_val, dtype=torch.float32, device=device).unsqueeze(1)

    # Shuffle pre-built training sequences (each sequence preserves internal chronological order)
    # to stabilize gradient descent without leaking future information into sequences.
    train_loader = DataLoader(
        TensorDataset(X_train_t, y_train_t),
        batch_size=min(batch_size, len(X_train_t)),
        shuffle=True,
    )

    model = StockLSTM(
        input_size=input_size,
        hidden_size=hidden_size,
        num_layers=num_layers,
        dropout=dropout,
        output_size=1,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())

    # HuberLoss resists extreme outlier earnings shocks in daily log returns
    criterion = nn.HuberLoss(delta=1.0) if prepared.target_mode == "log_return" else nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=4, min_lr=1e-5
    )

    train_losses: list[float] = []
    val_losses: list[float] = []
    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 1
    epochs_no_improve = 0
    early_stopped = False

    try:
        for epoch in range(1, epochs + 1):
            model.train()
            batch_loss_sum = 0.0
            sample_count = 0

            for batch_x, batch_y in train_loader:
                batch_x = batch_x.to(device)
                batch_y = batch_y.to(device)
                optimizer.zero_grad()
                preds = model(batch_x)
                loss = criterion(preds, batch_y)
                if not torch.isfinite(loss):
                    raise TrainingError("Training encountered non-finite loss (NaN/Inf).")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                batch_loss_sum += float(loss.item()) * len(batch_x)
                sample_count += len(batch_x)

            epoch_train_loss = batch_loss_sum / max(1, sample_count)

            model.eval()
            with torch.no_grad():
                val_preds = model(X_val_t)
                epoch_val_loss = float(criterion(val_preds, y_val_t).item())

            if not (math.isfinite(epoch_train_loss) and math.isfinite(epoch_val_loss)):
                raise TrainingError("Model produced invalid loss during validation.")

            scheduler.step(epoch_val_loss)
            train_losses.append(round(epoch_train_loss, 6))
            val_losses.append(round(epoch_val_loss, 6))

            if epoch_val_loss < best_val_loss - 1e-6:
                best_val_loss = epoch_val_loss
                best_state = copy.deepcopy(model.state_dict())
                best_epoch = epoch
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= patience:
                    early_stopped = True
                    break

    except TrainingError:
        raise
    except Exception as exc:
        raise TrainingError(f"LSTM model training failed: {exc}") from exc

    model.load_state_dict(best_state)
    model.eval()

    target_label = "LogRet" if prepared.target_mode == "log_return" else "Raw"
    training_info = {
        "model_name": f"LSTM-{num_layers}L-{hidden_size}U-{target_label}",
        "loss_function": "HuberLoss" if prepared.target_mode == "log_return" else "MSELoss",
        "epochs": len(train_losses),
        "max_epochs": epochs,
        "best_epoch": best_epoch,
        "early_stopped": early_stopped,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "final_lr": round(float(optimizer.param_groups[0]["lr"]), 6),
        "weight_decay": weight_decay,
        "hidden_size": hidden_size,
        "num_layers": num_layers,
        "dropout": dropout,
        "total_params": int(total_params),
        "params_per_sample": round(total_params / max(1, prepared.train_size), 2),
        "lookback": prepared.lookback,
        "feature_mode": prepared.feature_mode,
        "target_mode": prepared.target_mode,
        "feature_names": prepared.feature_names,
        "train_samples": prepared.train_size,
        "val_samples": prepared.val_size,
        "test_samples": prepared.test_size,
        "training_loss": train_losses,
        "validation_loss": val_losses,
        "final_train_loss": train_losses[-1],
        "final_val_loss": val_losses[-1],
        "best_val_loss": round(best_val_loss, 6),
    }
    return model, training_info
