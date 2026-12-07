import pytest

from tensorveil.secure_protocol import MaskedUpdateEnvelope, SecureRoundConfig


def make_config(**overrides):
    values = {
        "round_id": "round-001",
        "protocol_version": "v1",
        "participants": ("node_b", "node_a"),
        "parameter_count": 3,
    }
    values.update(overrides)
    return SecureRoundConfig(**values)


def make_envelope(config=None, **overrides):
    config = config or make_config()
    values = {
        "round_id": config.round_id,
        "protocol_version": config.protocol_version,
        "client_id": config.participants[0],
        "transcript_digest": config.transcript_digest,
        "message_id": "message-001",
        "masked_weighted_sum": (1.25, -2.5, 3.75),
    }
    values.update(overrides)
    return MaskedUpdateEnvelope(**values)


def test_config_sorts_roster_and_digest_is_deterministic():
    first = make_config()
    second = make_config(participants=("node_a", "node_b"))
    assert first.participants == ("node_a", "node_b")
    assert first.transcript_digest == second.transcript_digest


def test_config_digest_changes_when_round_binding_changes():
    first = make_config()
    changed = make_config(protocol_version="v2")
    assert first.transcript_digest != changed.transcript_digest


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"round_id": ""}, "round_id"),
        ({"protocol_version": ""}, "protocol_version"),
        ({"participants": ()}, "participants"),
        ({"participants": ("node_a", "node_a")}, "unique"),
        ({"parameter_count": 0}, "parameter_count"),
        ({"parameter_count": True}, "parameter_count"),
    ],
)
def test_invalid_round_config_is_rejected(overrides, message):
    with pytest.raises(ValueError, match=message):
        make_config(**overrides)


def test_envelope_validates_for_matching_round():
    config = make_config()
    envelope = make_envelope(config)
    envelope.validate_for(config)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("round_id", "round-other", "round_id"),
        ("protocol_version", "v2", "protocol_version"),
        ("client_id", "outsider", "roster"),
        ("transcript_digest", "0" * 64, "transcript_digest"),
    ],
)
def test_envelope_rejects_round_binding_mismatch(field, value, message):
    config = make_config()
    with pytest.raises(ValueError, match=message):
        make_envelope(config, **{field: value}).validate_for(config)


def test_envelope_rejects_wrong_vector_dimension():
    config = make_config()
    envelope = make_envelope(config, masked_weighted_sum=(1.0, 2.0))
    with pytest.raises(ValueError, match="dimensions"):
        envelope.validate_for(config)


@pytest.mark.parametrize("vector", [(), (1.0, float("nan"), 3.0), (1.0, float("inf"), 3.0), (1.0, True, 3.0)])
def test_envelope_rejects_invalid_vector_values(vector):
    config = make_config()
    with pytest.raises(ValueError):
        make_envelope(config, masked_weighted_sum=vector)


def test_envelope_rejects_invalid_digest_encoding():
    config = make_config()
    with pytest.raises(ValueError, match="hexadecimal"):
        make_envelope(config, transcript_digest="z" * 64)


def test_envelope_is_immutable_and_normalizes_vector_to_tuple():
    config = make_config()
    envelope = make_envelope(config, masked_weighted_sum=[1, 2, 3])
    assert envelope.masked_weighted_sum == (1.0, 2.0, 3.0)
    with pytest.raises(AttributeError):
        envelope.client_id = "changed"
