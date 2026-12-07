"""Protocol-neutral secure-round lifecycle model.

This module tracks round metadata and participant submission receipts only.
It does not implement cryptography, store update payloads, or aggregate updates.
It is intentionally separate from the plaintext FedAvg coordinator.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from threading import RLock
from typing import Sequence


class RoundStatus(str, Enum):
    """Lifecycle states for a secure-aggregation round."""

    COLLECTING = "collecting"
    COMPLETE = "complete"
    ABORTED = "aborted"


def _validate_text(value: str, field_name: str, max_length: int = 128) -> str:
    if not isinstance(value, str) or not value or len(value) > max_length:
        raise ValueError(f"{field_name} must contain 1 to {max_length} characters")
    return value


@dataclass
class SecureRoundState:
    """Track a fixed-roster round without handling cryptographic material.

    A submission receipt means only that the caller reports receiving a
    participant message with matching metadata. It does not authenticate that
    participant or prove that the message is cryptographically valid.
    """

    round_id: str
    participants: Sequence[str]
    parameter_count: int
    protocol_version: str = "1"
    _status: RoundStatus = field(default=RoundStatus.COLLECTING, init=False)
    _submitted: set[str] = field(default_factory=set, init=False, repr=False)
    _abort_reason: str | None = field(default=None, init=False)
    _lock: RLock = field(default_factory=RLock, init=False, repr=False)

    def __post_init__(self) -> None:
        _validate_text(self.round_id, "round_id")
        _validate_text(self.protocol_version, "protocol_version", 32)
        if isinstance(self.parameter_count, bool) or not isinstance(self.parameter_count, int):
            raise ValueError("parameter_count must be an integer")
        if not 1 <= self.parameter_count <= 1_000_000:
            raise ValueError("parameter_count must be between 1 and 1000000")
        roster = tuple(self.participants)
        if not roster:
            raise ValueError("At least one participant is required")
        for participant in roster:
            _validate_text(participant, "participant ID", 64)
        if len(set(roster)) != len(roster):
            raise ValueError("Participant IDs must be unique")
        self.participants = tuple(sorted(roster))

    @property
    def status(self) -> RoundStatus:
        with self._lock:
            return self._status

    @property
    def submitted_participants(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(sorted(self._submitted))

    @property
    def missing_participants(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(item for item in self.participants if item not in self._submitted)

    @property
    def abort_reason(self) -> str | None:
        with self._lock:
            return self._abort_reason

    def record_submission(
        self,
        client_id: str,
        *,
        round_id: str,
        protocol_version: str,
        parameter_count: int,
    ) -> RoundStatus:
        """Record a receipt after external authentication/validation.

        No payload is accepted or retained. A real protocol adapter must
        authenticate the sender and verify the cryptographic message first.
        """
        with self._lock:
            if self._status is not RoundStatus.COLLECTING:
                raise RuntimeError(f"Round is already {self._status.value}")
            if client_id not in self.participants:
                raise ValueError("Participant is not in this round's roster")
            if round_id != self.round_id:
                raise ValueError("Submission round_id does not match")
            if protocol_version != self.protocol_version:
                raise ValueError("Submission protocol_version does not match")
            if parameter_count != self.parameter_count:
                raise ValueError("Submission parameter_count does not match")
            if client_id in self._submitted:
                raise ValueError("Participant has already submitted")

            self._submitted.add(client_id)
            if len(self._submitted) == len(self.participants):
                self._status = RoundStatus.COMPLETE
            return self._status

    def abort(self, reason: str) -> RoundStatus:
        """Abort a collecting round; terminal states cannot be changed."""
        _validate_text(reason, "reason", 500)
        with self._lock:
            if self._status is not RoundStatus.COLLECTING:
                raise RuntimeError(f"Round is already {self._status.value}")
            self._abort_reason = reason
            self._status = RoundStatus.ABORTED
            return self._status
