"""PyTorch LSTM neural network architecture and checkpoint helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn


class StockLSTM(nn.Module):
    """Multi-layer LSTM regressor for time-series stock price forecasting."""

    def __init__(
        self,
        input_size: int = 1,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
        output_size: int = 1,
    ) -> None:
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout_rate = dropout if num_layers > 1 else 0.0
        self.output_size = output_size

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=self.dropout_rate,
        )
        self.dropout = nn.Dropout(p=dropout)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (batch_size, sequence_length, input_size)
        lstm_out, _ = self.lstm(x)
        # Use final timestep representation for next-step prediction
        last_hidden = lstm_out[:, -1, :]
        dropped = self.dropout(last_hidden)
        return self.fc(dropped)


def save_model(
    model: StockLSTM,
    filepath: str | Path,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Persist a trained StockLSTM checkpoint and architecture config."""
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "state_dict": model.state_dict(),
        "config": {
            "input_size": model.input_size,
            "hidden_size": model.hidden_size,
            "num_layers": model.num_layers,
            "dropout": model.dropout_rate,
            "output_size": model.output_size,
        },
        "metadata": metadata or {},
    }
    torch.save(checkpoint, path)
    return path


def load_model(filepath: str | Path, device: str = "cpu") -> tuple[StockLSTM, dict[str, Any]]:
    """Load a persisted StockLSTM checkpoint safely (weights_only=False for config dict)."""
    path = Path(filepath)
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    cfg = checkpoint["config"]
    model = StockLSTM(
        input_size=cfg["input_size"],
        hidden_size=cfg["hidden_size"],
        num_layers=cfg["num_layers"],
        dropout=cfg.get("dropout", 0.2),
        output_size=cfg.get("output_size", 1),
    ).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint.get("metadata", {})
