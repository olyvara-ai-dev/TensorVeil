import pytest

from tensorveil.secure_round import RoundStatus, SecureRoundState


def make_round():
    return SecureRoundState(
        round_id="round-001",
        participants=("node_b", "node_a"),
        parameter_count=4,
        protocol_version="v1",
    )


def submit(round_state, client_id):
    return round_state.record_submission(
        client_id,
        round_id="round-001",
        protocol_version="v1",
        parameter_count=4,
    )


def test_round_starts_collecting_with_fixed_sorted_roster():
    state = make_round()
    assert state.status is RoundStatus.COLLECTING
    assert state.participants == ("node_a", "node_b")
    assert state.missing_participants == ("node_a", "node_b")
    assert state.submitted_participants == ()


def test_round_completes_only_after_every_roster_member_submits():
    state = make_round()
    assert submit(state, "node_a") is RoundStatus.COLLECTING
    assert state.missing_participants == ("node_b",)
    assert submit(state, "node_b") is RoundStatus.COMPLETE
    assert state.missing_participants == ()
    assert state.submitted_participants == ("node_a", "node_b")


def test_unknown_participant_is_rejected():
    with pytest.raises(ValueError, match="roster"):
        submit(make_round(), "outsider")


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("round_id", "round-other", "round_id"),
        ("protocol_version", "v2", "protocol_version"),
        ("parameter_count", 5, "parameter_count"),
    ],
)
def test_mismatched_submission_metadata_is_rejected(field, value, message):
    state = make_round()
    metadata = {
        "round_id": "round-001",
        "protocol_version": "v1",
        "parameter_count": 4,
    }
    metadata[field] = value
    with pytest.raises(ValueError, match=message):
        state.record_submission("node_a", **metadata)


def test_duplicate_submission_is_rejected():
    state = make_round()
    submit(state, "node_a")
    with pytest.raises(ValueError, match="already submitted"):
        submit(state, "node_a")


def test_incomplete_round_can_be_aborted():
    state = make_round()
    submit(state, "node_a")
    assert state.abort("participant timeout") is RoundStatus.ABORTED
    assert state.abort_reason == "participant timeout"
    assert state.missing_participants == ("node_b",)


def test_aborted_round_rejects_late_submissions():
    state = make_round()
    state.abort("cancelled")
    with pytest.raises(RuntimeError, match="already aborted"):
        submit(state, "node_a")


def test_completed_round_cannot_be_aborted_or_modified():
    state = make_round()
    submit(state, "node_a")
    submit(state, "node_b")
    with pytest.raises(RuntimeError, match="already complete"):
        state.abort("too late")
    with pytest.raises(RuntimeError, match="already complete"):
        submit(state, "node_a")


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"round_id": ""}, "round_id"),
        ({"participants": ()}, "At least one participant"),
        ({"participants": ("node_a", "node_a")}, "unique"),
        ({"parameter_count": 0}, "parameter_count"),
        ({"parameter_count": True}, "parameter_count"),
        ({"protocol_version": ""}, "protocol_version"),
    ],
)
def test_invalid_round_configuration_is_rejected(kwargs, message):
    config = {
        "round_id": "round-001",
        "participants": ("node_a",),
        "parameter_count": 4,
        "protocol_version": "v1",
    }
    config.update(kwargs)
    with pytest.raises(ValueError, match=message):
        SecureRoundState(**config)


def test_abort_requires_a_nonempty_reason():
    with pytest.raises(ValueError, match="reason"):
        make_round().abort("")
