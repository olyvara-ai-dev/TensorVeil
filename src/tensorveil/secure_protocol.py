"""Protocol-neutral message contracts for secure aggregation.

These types validate structure and bind messages to a public round transcript.
They do NOT authenticate senders, verify cryptographic proofs, or provide
confidentiality. A reviewed protocol adapter must do those jobs.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from typing import Sequence


MAX_PARTICIPANTS = 256
MAX_PARAMETER_COUNT = 1_000_000
MAX_TEXT_LENGTH = 128


def _validate_text(value: str, field_name: str, max_length: int = MAX_TEXT_LENGTH) -> str:
    if not isinstance(value, str) or not value or len(value) > max_length:
        raise ValueError(f"{field_name} must contain 1 to {max_length} characters")
    return value


def _validate_vector(values: Sequence[float], parameter_count: int) -> tuple[float, ...]:
    if isinstance(values, (str, bytes)):
        raise ValueError("masked_weighted_sum must be a numeric sequence")
    try:
        vector = tuple(values)
    except TypeError as exc:
        raise ValueError("masked_weighted_sum must be a numeric sequence") from exc
    if len(vector) != parameter_count:
        raise ValueError("masked_weighted_sum dimensions do not match parameter_count")

    normalized: list[float] = []
    for value in vector:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("masked_weighted_sum must contain only real numbers")
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("masked_weighted_sum must contain only finite values")
        normalized.append(number)
    return tuple(normalized)


@dataclass(frozen=True)
class SecureRoundConfig:
    """Immutable public configuration shared by every participant in a round."""

    round_id: str
    protocol_version: str
    participants: tuple[str, ...]
    parameter_count: int

    def __post_init__(self) -> None:
        _validate_text(self.round_id, "round_id")
        _validate_text(self.protocol_version, "protocol_version", 32)
        if isinstance(self.parameter_count, bool) or not isinstance(self.parameter_count, int):
            raise ValueError("parameter_count must be an integer")
        if not 1 <= self.parameter_count <= MAX_PARAMETER_COUNT:
            raise ValueError(f"parameter_count must be between 1 and {MAX_PARAMETER_COUNT}")

        try:
            roster = tuple(self.participants)
        except TypeError as exc:
            raise ValueError("participants must be a sequence of participant IDs") from exc
        if not 1 <= len(roster) <= MAX_PARTICIPANTS:
            raise ValueError(f"participants must contain 1 to {MAX_PARTICIPANTS} members")
        for participant in roster:
            _validate_text(participant, "participant ID", 64)
        if len(set(roster)) != len(roster):
            raise ValueError("Participant IDs must be unique")
        object.__setattr__(self, "participants", tuple(sorted(roster)))

    @property
    def transcript_digest(self) -> str:
        """Return a deterministic public digest; this is not authentication."""
        transcript = {
            "round_id": self.round_id,
            "protocol_version": self.protocol_version,
            "participants": list(self.participants),
            "parameter_count": self.parameter_count,
        }
        encoded = json.dumps(
            transcript, sort_keys=True, separators=(",", ":"), ensure_ascii=True
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class MaskedUpdateEnvelope:
    """Structurally validated masked update message for one configured round.

    The vector is expected to be masked by a future reviewed protocol adapter.
    This class does not check that claim or make the vector confidential.
    """

    round_id: str
    protocol_version: str
    client_id: str
    transcript_digest: str
    message_id: str
    masked_weighted_sum: tuple[float, ...]

    def __post_init__(self) -> None:
        _validate_text(self.round_id, "round_id")
        _validate_text(self.protocol_version, "protocol_version", 32)
        _validate_text(self.client_id, "client_id", 64)
        _validate_text(self.transcript_digest, "transcript_digest", 64)
        _validate_text(self.message_id, "message_id", 128)
        if len(self.transcript_digest) != 64:
            raise ValueError("transcript_digest must be a 64-character SHA-256 hex digest")
        try:
            int(self.transcript_digest, 16)
        except ValueError as exc:
            raise ValueError("transcript_digest must be hexadecimal") from exc
        vector = tuple(self.masked_weighted_sum)
        if not vector or len(vector) > MAX_PARAMETER_COUNT:
            raise ValueError("masked_weighted_sum has an invalid number of parameters")
        normalized = _validate_vector(vector, len(vector))
        object.__setattr__(self, "masked_weighted_sum", normalized)

    def validate_for(self, config: SecureRoundConfig) -> None:
        """Reject messages not bound to this exact public round configuration."""
        if self.round_id != config.round_id:
            raise ValueError("Envelope round_id does not match")
        if self.protocol_version != config.protocol_version:
            raise ValueError("Envelope protocol_version does not match")
        if self.client_id not in config.participants:
            raise ValueError("Envelope client_id is not in the round roster")
        if self.transcript_digest != config.transcript_digest:
            raise ValueError("Envelope transcript_digest does not match")
        if len(self.masked_weighted_sum) != config.parameter_count:
            raise ValueError("Envelope parameter dimensions do not match")
