import numpy as np
import pytest
from tensorveil.aggregation import ModelUpdate, aggregate_updates

def test_weighted_aggregation():
    updates = [
        ModelUpdate("a", np.array([1.0, 3.0]), 1),
        ModelUpdate("b", np.array([5.0, 7.0]), 3),
    ]
    np.testing.assert_allclose(
        aggregate_updates(updates), np.array([4.0, 6.0])
    )

def test_empty_updates_rejected():
    with pytest.raises(ValueError):
        aggregate_updates([])

def test_mismatched_dimensions_rejected():
    updates = [
        ModelUpdate("a", np.array([1.0, 2.0]), 10),
        ModelUpdate("b", np.array([1.0]), 10),
    ]
    with pytest.raises(ValueError):
        aggregate_updates(updates)

def test_non_finite_weights_rejected():
    with pytest.raises(ValueError):
        aggregate_updates([ModelUpdate("a", np.array([np.nan]), 10)])
