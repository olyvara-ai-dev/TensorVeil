"""INSECURE TEST-ONLY secure-aggregation simulator.

This module demonstrates pairwise-mask cancellation algebra. It is NOT a
cryptographic protocol: masks are supplied by the caller, there is no key
agreement or authentication, and it must never protect real model updates.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Mapping, Sequence

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class MaskedUpdate:
    """A weighted, pairwise-masked update without its individual sample count."""

    client_id: str
    masked_weighted_sum: NDArray[np.float64]


def _validate_roster(participants: Sequence[str]) -> tuple[str, ...]:
    roster = tuple(participants)
    if not roster:
        raise ValueError("At least one participant is required")
    if any(not isinstance(item, str) or not item or len(item) > 64 for item in roster):
        raise ValueError("Participant IDs must contain 1 to 64 characters")
    if len(set(roster)) != len(roster):
        raise ValueError("Participant IDs must be unique")
    return tuple(sorted(roster))


def _validate_pairwise_masks(
    participants: tuple[str, ...],
    pairwise_masks: Mapping[tuple[str, str], Sequence[float]],
    parameter_count: int,
) -> dict[tuple[str, str], NDArray[np.float64]]:
    expected_pairs = set(combinations(participants, 2))
    supplied_pairs = set(pairwise_masks)
    if supplied_pairs != expected_pairs:
        raise ValueError("A mask is required for every participant pair and no others")

    validated: dict[tuple[str, str], NDArray[np.float64]] = {}
    for pair, raw_mask in pairwise_masks.items():
        mask = np.asarray(raw_mask, dtype=np.float64)
        if mask.shape != (parameter_count,):
            raise ValueError("Pairwise mask dimensions do not match model parameters")
        if not np.all(np.isfinite(mask)):
            raise ValueError("Pairwise masks must contain only finite values")
        validated[pair] = mask
    return validated


def mask_update_for_simulation(
    client_id: str,
    weights: Sequence[float],
    num_examples: int,
    participants: Sequence[str],
    pairwise_masks: Mapping[tuple[str, str], Sequence[float]],
) -> MaskedUpdate:
    """Weight and mask one client update using caller-supplied test masks.

    The lower-sorted participant adds a pair mask; the higher-sorted
    participant subtracts it. The pair therefore cancels when all masked
    submissions are summed. No sample count is included in the returned
    submission; the aggregator receives only the approved round total.
    """
    roster = _validate_roster(participants)
    if client_id not in roster:
        raise ValueError("Client is not in the participant roster")
    if isinstance(num_examples, bool) or not isinstance(num_examples, int):
        raise ValueError("num_examples must be an integer")
    if num_examples <= 0 or num_examples > 1_000_000:
        raise ValueError("num_examples must be between 1 and 1000000")

    vector = np.asarray(weights, dtype=np.float64)
    if vector.ndim != 1 or vector.size == 0:
        raise ValueError("Model weights must be a non-empty one-dimensional vector")
    if not np.all(np.isfinite(vector)):
        raise ValueError("Model weights must contain only finite values")

    masks = _validate_pairwise_masks(roster, pairwise_masks, vector.size)
    masked = vector * num_examples
    for peer in roster:
        if peer == client_id:
            continue
        pair = tuple(sorted((client_id, peer)))
        if client_id == pair[0]:
            masked = masked + masks[pair]
        else:
            masked = masked - masks[pair]

    return MaskedUpdate(client_id, np.asarray(masked, dtype=np.float64))


def aggregate_masked_updates(
    submissions: Sequence[MaskedUpdate],
    participants: Sequence[str],
    total_examples: int,
) -> NDArray[np.float64]:
    """Aggregate a complete roster of masked weighted updates.

    This function sees masked vectors and the approved total sample count,
    not individual plaintext updates or individual sample counts.
    """
    roster = _validate_roster(participants)
    if isinstance(total_examples, bool) or not isinstance(total_examples, int):
        raise ValueError("total_examples must be an integer")
    if total_examples <= 0:
        raise ValueError("total_examples must be positive")
    if len(submissions) != len(roster):
        raise ValueError("Every participant must submit exactly one update")

    by_client: dict[str, NDArray[np.float64]] = {}
    reference_shape: tuple[int, ...] | None = None
    for submission in submissions:
        if submission.client_id not in roster:
            raise ValueError("Submission is from a participant outside the roster")
        if submission.client_id in by_client:
            raise ValueError("Duplicate participant submission")
        vector = np.asarray(submission.masked_weighted_sum, dtype=np.float64)
        if vector.ndim != 1 or vector.size == 0:
            raise ValueError("Masked update must be a non-empty one-dimensional vector")
        if reference_shape is None:
            reference_shape = vector.shape
        if vector.shape != reference_shape:
            raise ValueError("Masked update dimensions do not match")
        if not np.all(np.isfinite(vector)):
            raise ValueError("Masked updates must contain only finite values")
        by_client[submission.client_id] = vector

    if set(by_client) != set(roster):
        raise ValueError("Every participant must submit exactly one update")

    summed = np.zeros(reference_shape, dtype=np.float64)
    for client_id in roster:
        summed += by_client[client_id]
    return summed / total_examples
