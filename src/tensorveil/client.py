from dataclasses import dataclass
import numpy as np
from numpy.typing import NDArray
from tensorveil.aggregation import ModelUpdate

@dataclass
class FederatedClient:
    client_id: str
    features: NDArray[np.float64]
    labels: NDArray[np.float64]

    def __post_init__(self) -> None:
        if self.features.ndim != 2 or self.labels.ndim != 1:
            raise ValueError("Features must be 2D and labels 1D.")
        if len(self.features) != len(self.labels) or len(self.labels) == 0:
            raise ValueError("Invalid dataset dimensions.")
        if not np.all(np.isfinite(self.features)):
            raise ValueError("Features must be finite.")
        if not np.all(np.isin(self.labels, [0.0, 1.0])):
            raise ValueError("Labels must be binary.")

    def train(self, global_weights: NDArray[np.float64],
              epochs: int = 5, learning_rate: float = 0.2) -> ModelUpdate:
        if epochs <= 0 or learning_rate <= 0:
            raise ValueError("Training parameters must be positive.")

        weights = global_weights.copy()
        n = len(self.labels)

        for _ in range(epochs):
            logits = self.features @ weights
            predictions = 1.0 / (1.0 + np.exp(-np.clip(logits, -30, 30)))
            gradient = self.features.T @ (predictions - self.labels) / n
            weights -= learning_rate * gradient

        return ModelUpdate(self.client_id, weights, n)
