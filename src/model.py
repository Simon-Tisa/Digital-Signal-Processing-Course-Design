"""PyTorch MLP model for 52-dimensional MFCC statistical features."""

from __future__ import annotations

import torch
import torch.nn as nn

from config import DROPOUT_RATE, HIDDEN_DIM_1, HIDDEN_DIM_2, INPUT_DIM, NUM_CLASSES


class MFCCMLP(nn.Module):
    """MLP classifier that returns raw logits for six speech command classes."""

    def __init__(
        self,
        input_dim: int = INPUT_DIM,
        hidden_dim_1: int = HIDDEN_DIM_1,
        hidden_dim_2: int = HIDDEN_DIM_2,
        num_classes: int = NUM_CLASSES,
        dropout_rate: float = DROPOUT_RATE,
    ):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim_1),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim_1, hidden_dim_2),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim_2, num_classes),
        )

    def forward(self, x):
        """Return raw class logits."""
        return self.network(x)


def build_model() -> MFCCMLP:
    """Create the configured MFCC MLP model."""
    return MFCCMLP()


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters in a model."""
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def main() -> None:
    """Print model structure and trainable parameter count."""
    model = build_model()
    print(model)
    print(f"Trainable parameters: {count_parameters(model)}")
    dummy_input = torch.randn(2, INPUT_DIM)
    logits = model(dummy_input)
    print(f"Dummy logits shape: {tuple(logits.shape)}")


if __name__ == "__main__":
    main()
