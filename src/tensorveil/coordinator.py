from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from threading import RLock

import numpy as np


@dataclass(frozen=True)
class SubmittedUpdate:
    client_id: str
    round_number: int
    weights: np.ndarray
    num_examples: int


class Coordinator:
    """FedAvg coordinator with optional SQLite-backed durable state.

    Persistence protects availability and continuity; it does not provide
    secure aggregation or confidentiality for stored model updates.
    """

    def __init__(
        self,
        parameter_count: int = 4,
        db_path: str | Path | None = None,
    ) -> None:
        if parameter_count <= 0:
            raise ValueError("parameter_count must be positive")
        self.parameter_count = parameter_count
        self.db_path = str(db_path) if db_path is not None else None
        self._lock = RLock()
        self._clients: set[str] = set()
        self._pending: dict[str, SubmittedUpdate] = {}
        self._round_number = 1
        self._global_weights = np.zeros(parameter_count, dtype=np.float64)
        self._history: list[dict] = []

        if self.db_path is not None:
            self._initialize_database()
            self._load_state()

    def _connect(self) -> sqlite3.Connection:
        if self.db_path is None:
            raise RuntimeError("Persistence is not enabled")
        connection = sqlite3.connect(self.db_path, timeout=10.0)
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA synchronous=FULL")
        return connection

    def _initialize_database(self) -> None:
        Path(self.db_path).expanduser().resolve().parent.mkdir(
            parents=True, exist_ok=True
        )
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS coordinator_state (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    parameter_count INTEGER NOT NULL,
                    payload TEXT NOT NULL
                )
                """
            )

    def _state_payload(self) -> dict:
        return {
            "round": self._round_number,
            "clients": sorted(self._clients),
            "pending": {
                client_id: {
                    "round_number": update.round_number,
                    "weights": update.weights.tolist(),
                    "num_examples": update.num_examples,
                }
                for client_id, update in self._pending.items()
            },
            "global_weights": self._global_weights.tolist(),
            "history": self._history,
        }

    def _persist_locked(self) -> None:
        if self.db_path is None:
            return
        payload = json.dumps(self._state_payload(), allow_nan=False)
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO coordinator_state (id, parameter_count, payload)
                VALUES (1, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    parameter_count = excluded.parameter_count,
                    payload = excluded.payload
                """,
                (self.parameter_count, payload),
            )

    def _load_state(self) -> None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT parameter_count, payload FROM coordinator_state WHERE id = 1"
            ).fetchone()

        if row is None:
            return
        stored_parameter_count, raw_payload = row
        if stored_parameter_count != self.parameter_count:
            raise ValueError(
                "Stored coordinator parameter_count does not match configuration"
            )

        payload = json.loads(raw_payload)
        round_number = payload["round"]
        clients = set(payload["clients"])
        global_weights = np.asarray(payload["global_weights"], dtype=np.float64)
        if not isinstance(round_number, int) or round_number < 1:
            raise ValueError("Stored coordinator round is invalid")
        if global_weights.shape != (self.parameter_count,) or not np.all(
            np.isfinite(global_weights)
        ):
            raise ValueError("Stored global model weights are invalid")

        pending: dict[str, SubmittedUpdate] = {}
        for client_id, item in payload["pending"].items():
            vector = np.asarray(item["weights"], dtype=np.float64)
            count = item["num_examples"]
            pending_round = item["round_number"]
            if (
                client_id not in clients
                or pending_round != round_number
                or vector.shape != (self.parameter_count,)
                or not np.all(np.isfinite(vector))
                or not isinstance(count, int)
                or count <= 0
            ):
                raise ValueError("Stored pending update is invalid")
            pending[client_id] = SubmittedUpdate(
                client_id, pending_round, vector, count
            )

        if len(pending) >= len(clients) and clients:
            raise ValueError("Stored coordinator round state is inconsistent")

        self._round_number = round_number
        self._clients = clients
        self._pending = pending
        self._global_weights = global_weights
        self._history = payload["history"]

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
            self._persist_locked()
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

            self._persist_locked()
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
