from __future__ import annotations

import json
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen


class CoordinatorAPIError(RuntimeError):
    """An HTTP or transport error returned by the TensorVeil coordinator."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class NodeClient:
    """Small standard-library client for an authenticated TensorVeil node API.

    This client transports model updates; it does not encrypt or securely
    aggregate them. Use HTTPS outside local development.
    """

    def __init__(self, base_url: str, token: str, timeout: float = 10.0) -> None:
        parsed = urlparse(base_url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("base_url must be an absolute HTTP(S) URL")
        if not token or not token.strip():
            raise ValueError("token must not be empty")
        if timeout <= 0:
            raise ValueError("timeout must be positive")

        self.base_url = base_url.rstrip("/")
        self._token = token
        self.timeout = timeout

    def state(self) -> dict:
        return self._request("GET", "/api/coordinator/state")

    def register(self, client_id: str) -> dict:
        return self._request("POST", "/api/nodes/register", {"client_id": client_id})

    def submit_update(
        self,
        client_id: str,
        round_number: int,
        weights: list[float],
        num_examples: int,
    ) -> dict:
        return self._request(
            "POST",
            "/api/nodes/update",
            {
                "client_id": client_id,
                "round_number": round_number,
                "weights": weights,
                "num_examples": num_examples,
            },
        )

    def _request(self, method: str, path: str, payload: dict | None = None) -> dict:
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        headers = {"Authorization": f"Bearer {self._token}"}
        if data is not None:
            headers["Content-Type"] = "application/json"

        request = Request(
            f"{self.base_url}{path}",
            data=data,
            headers=headers,
            method=method,
        )

        try:
            with urlopen(request, timeout=self.timeout) as response:
                body = response.read()
        except HTTPError as exc:
            try:
                error_body = json.loads(exc.read().decode("utf-8"))
                detail = error_body.get("detail", str(exc))
            except (UnicodeDecodeError, json.JSONDecodeError, AttributeError):
                detail = str(exc)
            raise CoordinatorAPIError(
                str(detail), status_code=exc.code
            ) from exc
        except (URLError, TimeoutError) as exc:
            raise CoordinatorAPIError(f"Coordinator connection failed: {exc}") from exc

        try:
            result = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise CoordinatorAPIError("Coordinator returned invalid JSON") from exc

        if not isinstance(result, dict):
            raise CoordinatorAPIError("Coordinator response must be a JSON object")
        return result
