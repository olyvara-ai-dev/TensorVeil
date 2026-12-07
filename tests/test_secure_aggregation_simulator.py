import numpy as np
import pytest

from tensorveil.secure_aggregation_simulator import (
    MaskedUpdate,
    aggregate_masked_updates,
    mask_update_for_simulation,
)


ROSTER = ("node_a", "node_b", "node_c")
MASKS = {
    ("node_a", "node_b"): [0.5, -1.0],
    ("node_a", "node_c"): [2.0, 0.25],
    ("node_b", "node_c"): [-0.75, 1.5],
}


def _submissions():
    local_updates = {
        "node_a": ([1.0, 3.0], 2),
        "node_b": ([5.0, 7.0], 3),
        "node_c": ([9.0, 11.0], 5),
    }
    return [
        mask_update_for_simulation(
            client_id, weights, count, ROSTER, MASKS
        )
        for client_id, (weights, count) in local_updates.items()
    ]


def test_pairwise_masks_cancel_and_match_weighted_average():
    result = aggregate_masked_updates(
        _submissions(), ROSTER, total_examples=10
    )
    expected = (2 * np.array([1.0, 3.0])
                + 3 * np.array([5.0, 7.0])
                + 5 * np.array([9.0, 11.0])) / 10
    np.testing.assert_allclose(result, expected)


def test_masked_submission_does_not_include_individual_sample_count():
    submission = mask_update_for_simulation(
        "node_a", [1.0, 3.0], 2, ROSTER, MASKS
    )
    assert not hasattr(submission, "num_examples")
    assert not hasattr(submission, "weights")


def test_unknown_participant_cannot_create_masked_update():
    with pytest.raises(ValueError, match="not in the participant roster"):
        mask_update_for_simulation(
            "outsider", [1.0, 2.0], 2, ROSTER, MASKS
        )


def test_missing_pairwise_mask_is_rejected():
    with pytest.raises(ValueError, match="every participant pair"):
        mask_update_for_simulation(
            "node_a", [1.0, 2.0], 2, ROSTER,
            {("node_a", "node_b"): [0.0, 0.0]},
        )


def test_incomplete_round_is_rejected():
    with pytest.raises(ValueError, match="Every participant"):
        aggregate_masked_updates(_submissions()[:2], ROSTER, 10)


def test_duplicate_submission_is_rejected():
    submissions = _submissions()
    submissions[-1] = MaskedUpdate("node_b", submissions[-1].masked_weighted_sum)
    with pytest.raises(ValueError, match="Duplicate"):
        aggregate_masked_updates(submissions, ROSTER, 10)


def test_non_finite_pairwise_mask_is_rejected():
    masks = dict(MASKS)
    masks[("node_a", "node_b")] = [float("nan"), 0.0]
    with pytest.raises(ValueError, match="finite"):
        mask_update_for_simulation("node_a", [1.0, 2.0], 2, ROSTER, masks)


def test_non_finite_masked_submission_is_rejected():
    submissions = _submissions()
    submissions[0] = MaskedUpdate("node_a", np.array([float("inf"), 0.0]))
    with pytest.raises(ValueError, match="finite"):
        aggregate_masked_updates(submissions, ROSTER, 10)


def test_duplicate_roster_entries_are_rejected():
    with pytest.raises(ValueError, match="unique"):
        mask_update_for_simulation(
            "node_a", [1.0, 2.0], 2, ("node_a", "node_a"), {}
        )


def test_invalid_total_examples_is_rejected():
    with pytest.raises(ValueError, match="positive"):
        aggregate_masked_updates(_submissions(), ROSTER, 0)
