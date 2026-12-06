import numpy as np
import pytest

from tensorveil.coordinator import Coordinator


def test_two_clients_complete_a_round_with_weighted_average():
    coordinator = Coordinator(parameter_count=2)
    coordinator.register("node_a")
    coordinator.register("node_b")

    first = coordinator.submit("node_a", 1, [1.0, 3.0], 1)
    assert first["round_completed"] is False
    assert first["pending_clients"] == ["node_a"]

    second = coordinator.submit("node_b", 1, [5.0, 7.0], 3)
    assert second["round_completed"] is True
    np.testing.assert_allclose(second["global_weights"], [4.0, 6.0])
    assert second["round"] == 2
    assert second["history"][0]["participants"] == 2


def test_unregistered_client_cannot_submit():
    coordinator = Coordinator()
    with pytest.raises(ValueError, match="register"):
        coordinator.submit("unknown", 1, [0.0] * 4, 10)


def test_duplicate_submission_is_rejected():
    coordinator = Coordinator()
    coordinator.register("node_a")
    coordinator.register("node_b")
    coordinator.submit("node_a", 1, [0.0] * 4, 10)
    with pytest.raises(ValueError, match="already submitted"):
        coordinator.submit("node_a", 1, [0.0] * 4, 10)


def test_invalid_parameter_vector_is_rejected():
    coordinator = Coordinator()
    coordinator.register("node_a")
    with pytest.raises(ValueError, match="exactly"):
        coordinator.submit("node_a", 1, [0.0, 1.0], 10)


def test_non_finite_parameter_is_rejected():
    coordinator = Coordinator()
    coordinator.register("node_a")
    with pytest.raises(ValueError, match="finite"):
        coordinator.submit("node_a", 1, [0.0, 0.0, float("nan"), 0.0], 10)


def test_stale_round_is_rejected():
    coordinator = Coordinator()
    coordinator.register("node_a")
    with pytest.raises(ValueError, match="Expected round"):
        coordinator.submit("node_a", 2, [0.0] * 4, 10)



def test_registered_clients_and_model_state_survive_restart(tmp_path):
    database = tmp_path / "coordinator.sqlite3"
    first = Coordinator(parameter_count=2, db_path=database)
    first.register("node_a")
    first.register("node_b")
    first.submit("node_a", 1, [2.0, 4.0], 2)

    restarted = Coordinator(parameter_count=2, db_path=database)
    state = restarted.snapshot()
    assert state["round"] == 1
    assert state["registered_clients"] == ["node_a", "node_b"]
    assert state["pending_clients"] == ["node_a"]

    result = restarted.submit("node_b", 1, [6.0, 8.0], 2)
    assert result["round_completed"] is True
    np.testing.assert_allclose(result["global_weights"], [4.0, 6.0])

    after_second_restart = Coordinator(parameter_count=2, db_path=database)
    final_state = after_second_restart.snapshot()
    assert final_state["round"] == 2
    assert final_state["history"][0]["participants"] == 2
    np.testing.assert_allclose(final_state["global_weights"], [4.0, 6.0])


def test_database_rejects_different_parameter_count(tmp_path):
    database = tmp_path / "coordinator.sqlite3"
    Coordinator(parameter_count=2, db_path=database).register("node_a")

    with pytest.raises(ValueError, match="parameter_count"):
        Coordinator(parameter_count=4, db_path=database)


def test_database_persists_pending_update_without_completing_round(tmp_path):
    database = tmp_path / "coordinator.sqlite3"
    coordinator = Coordinator(parameter_count=2, db_path=database)
    coordinator.register("node_a")
    coordinator.register("node_b")
    coordinator.submit("node_a", 1, [1.0, 2.0], 5)

    restored = Coordinator(parameter_count=2, db_path=database)
    with pytest.raises(ValueError, match="already submitted"):
        restored.submit("node_a", 1, [3.0, 4.0], 5)
