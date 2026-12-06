from __future__ import annotations

from dataclasses import dataclass
from threading import RLock

import numpy as np


@dataclass(frozen=True)
class SubmittedUpdate:
    client_id: str
    round_number: int
    weights: np.ndarray
    num_examples: int


class Coordinator:
    """In-memory FedAvg coordinator for a small development deployment.

    This coordinates model updates; it does not provide secure aggregation.
    """

    def __init__(self, parameter_count: int = 4) -> None:
        if parameter_count <= 0:
            raise ValueError("parameter_count must be positive")
        self.parameter_count = parameter_count
        self._lock = RLock()
        self._clients: set[str] = set()
        self._pending: dict[str, SubmittedUpdate] = {}
        self._round_number = 1
        self._global_weights = np.zeros(parameter_count, dtype=np.float64)
        self._history: list[dict] = []

    def register(self, client_id: str) -> dict:
        client_id = client_id.strip()
        if not client_id or len(client_id) > 64:
            raise ValueError("client_id must contain 1 to 64 characters")
        if not all(ch.isalnum() or ch in "_-" for ch in client_id):
            raise ValueError("client_id may contain only letters, numbers, '_' and '-'")

        with self._lock:
            if self._pending:
                raise ValueError("Cannot change participants during an active round")
            if client_id in self._clients:
                raise ValueError("Client is already registered")
            self._clients.add(client_id)
            return self.snapshot()

    def submit(
        self,
        client_id: str,
        round_number: int,
        weights: list[float],
        num_examples: int,
    ) -> dict:
        with self._lock:
            if client_id not in self._clients:
                raise ValueError("Client must register before submitting an update")
            if round_number != self._round_number:
                raise ValueError(f"Expected round {self._round_number}")
            if client_id in self._pending:
                raise ValueError("Client has already submitted for this round")
            if num_examples <= 0 or num_examples > 1_000_000:
                raise ValueError("num_examples must be between 1 and 1000000")

            vector = np.asarray(weights, dtype=np.float64)
            if vector.shape != (self.parameter_count,):
                raise ValueError(f"Expected exactly {self.parameter_count} model parameters")
            if not np.all(np.isfinite(vector)):
                raise ValueError("Model parameters must be finite")

            self._pending[client_id] = SubmittedUpdate(
                client_id, round_number, vector, num_examples
            )

            completed = len(self._pending) == len(self._clients)
            if completed:
                total = sum(item.num_examples for item in self._pending.values())
                aggregate = np.zeros(self.parameter_count, dtype=np.float64)
                for item in self._pending.values():
                    aggregate += (item.num_examples / total) * item.weights

                self._global_weights = aggregate
                self._history.append({
                    "round": self._round_number,
                    "weights": aggregate.tolist(),
                    "participants": len(self._clients),
                    "examples": total,
                })
                self._pending.clear()
                self._round_number += 1

            result = self.snapshot()
            result["round_completed"] = completed
            return result

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "round": self._round_number,
                "registered_clients": sorted(self._clients),
                "pending_clients": sorted(self._pending),
                "expected_updates": len(self._clients),
                "global_weights": self._global_weights.tolist(),
                "history": list(self._history),
            }
