import io
import json
from urllib.error import HTTPError
from unittest.mock import patch

import pytest

from tensorveil.node import CoordinatorAPIError, NodeClient


def test_register_sends_authenticated_json_request():
    response = io.BytesIO(b'{"registered_clients":["node_a"]}')
    client = NodeClient("http://localhost:8001/", "test-token")

    with patch("tensorveil.node.urlopen", return_value=response) as mocked:
        result = client.register("node_a")

    request = mocked.call_args.args[0]
    assert request.full_url == "http://localhost:8001/api/nodes/register"
    assert request.get_method() == "POST"
    assert request.get_header("Authorization") == "Bearer test-token"
    assert json.loads(request.data) == {"client_id": "node_a"}
    assert result["registered_clients"] == ["node_a"]


def test_state_uses_get():
    response = io.BytesIO(b'{"round":1}')
    client = NodeClient("http://localhost:8001", "test-token")

    with patch("tensorveil.node.urlopen", return_value=response) as mocked:
        assert client.state() == {"round": 1}

    request = mocked.call_args.args[0]
    assert request.get_method() == "GET"
    assert request.data is None


def test_submit_update_sends_all_update_fields():
    response = io.BytesIO(b'{"round_completed":true}')
    client = NodeClient("http://localhost:8001", "test-token")

    with patch("tensorveil.node.urlopen", return_value=response) as mocked:
        result = client.submit_update("node_a", 1, [0.1, 0.2], 25)

    request = mocked.call_args.args[0]
    assert json.loads(request.data) == {
        "client_id": "node_a",
        "round_number": 1,
        "weights": [0.1, 0.2],
        "num_examples": 25,
    }
    assert result["round_completed"] is True


def test_http_errors_preserve_status_and_detail():
    error = HTTPError(
        "http://localhost:8001/api/coordinator/state",
        401,
        "Unauthorized",
        {},
        io.BytesIO(b'{"detail":"Invalid node API credentials"}'),
    )
    client = NodeClient("http://localhost:8001", "wrong-token")

    with patch("tensorveil.node.urlopen", side_effect=error):
        with pytest.raises(CoordinatorAPIError, match="Invalid node API credentials") as exc:
            client.state()

    assert exc.value.status_code == 401


@pytest.mark.parametrize(
    ("base_url", "token", "timeout"),
    [
        ("not-a-url", "token", 10),
        ("http://localhost:8001", "", 10),
        ("http://localhost:8001", "token", 0),
    ],
)
def test_invalid_client_configuration_is_rejected(base_url, token, timeout):
    with pytest.raises(ValueError):
        NodeClient(base_url, token, timeout)
