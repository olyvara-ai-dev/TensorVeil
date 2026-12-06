from dataclasses import dataclass
import numpy as np
from numpy.typing import NDArray

@dataclass(frozen=True)
class ModelUpdate:
    client_id: str
    weights: NDArray[np.float64]
    num_examples: int

def aggregate_updates(updates: list[ModelUpdate]) -> NDArray[np.float64]:
    if not updates:
        raise ValueError("At least one update is required.")

    if any(u.num_examples <= 0 for u in updates):
        raise ValueError("Client sample count must be positive.")

    reference_shape = updates[0].weights.shape

    for update in updates:
        if update.weights.shape != reference_shape:
            raise ValueError("Model weight dimensions do not match.")
        if not np.all(np.isfinite(update.weights)):
            raise ValueError("Model weights must be finite.")

    total_examples = sum(u.num_examples for u in updates)
    result = np.zeros(reference_shape, dtype=np.float64)

    for update in updates:
        result += (update.num_examples / total_examples) * update.weights

    return result
