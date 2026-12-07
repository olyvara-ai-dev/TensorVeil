# TensorVeil

Privacy-preserving AI infrastructure — **Intelligence without exposure.**

## Current capabilities

- Local federated-learning simulation with weighted model aggregation.
- FastAPI dashboard and model-training visualization.
- Development coordinator API for registering independent clients and collecting per-round model updates.
- Standard-library Python node client for authenticated coordinator communication.
- Bearer-token authentication for coordinator/node endpoints.
- Validation for client identity, round sequence, update dimensions, sample counts, and finite model parameters.

## Run the dashboard

```bash
python -m pip install -e ".[dev]"
uvicorn tensorveil.web:app --reload --host 0.0.0.0 --port 8000
```

Open port **8000** in the GitHub Codespaces **Ports** tab.

## Enable the development node API

Set a private token in your Codespaces terminal before starting the server:

```bash
export TENSORVEIL_NODE_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
uvicorn tensorveil.web:app --reload --host 0.0.0.0 --port 8000
```

Keep this token private. Do not commit it or paste it into source files.

Authenticated endpoints:

- `GET /api/coordinator/state`
- `POST /api/nodes/register` with JSON `{"client_id":"node_a"}`
- `POST /api/nodes/update` with JSON containing `client_id`, `round_number`, `weights` (four numbers), and `num_examples`

Send the token as an HTTP header: `Authorization: Bearer YOUR_TOKEN`.

A round completes when every registered node has submitted exactly one valid update. The coordinator applies sample-count-weighted averaging.

## Coordinator persistence

The API coordinator persists its state to SQLite by default at `tensorveil.db`
in the working directory. Override the location with `TENSORVEIL_DB_PATH`:

```bash
export TENSORVEIL_DB_PATH="$PWD/.tensorveil/coordinator.sqlite3"
```

The database directory is created automatically. Back up this file as part of
your development workflow. SQLite persistence retains registered nodes,
in-progress submissions, global weights, and completed-round history across
server restarts. Keep the database private: it contains model updates and is
not encrypted by this prototype.

For isolated in-memory use in Python, construct `Coordinator()` without
`db_path`. For a persistent coordinator, pass a filesystem path:
`Coordinator(db_path="tensorveil.db")`.

## Use the Python node client

The `NodeClient` wraps the authenticated HTTP API. It uses only the Python standard library:

```python
import os
from tensorveil.node import NodeClient

node = NodeClient(
    base_url="http://localhost:8001",
    token=os.environ["TENSORVEIL_NODE_TOKEN"],
)

node.register("node_a")
state = node.state()
print("Current round:", state["round"])

result = node.submit_update(
    client_id="node_a",
    round_number=state["round"],
    weights=[0.1, 0.2, 0.3, 0.4],
    num_examples=100,
)
print("Round completed:", result["round_completed"])
```

Use HTTPS outside local development. Do not print, commit, or share the token. The client does not encrypt model updates or provide secure aggregation.

## Security status and limitations

TensorVeil is currently a development prototype, not production-ready privacy infrastructure.

- The coordinator receives and persists each node's plaintext model update before aggregation.
- SQLite persistence provides continuity, not encryption or confidentiality.
- The development API uses one shared bearer token; it does not yet provide distinct cryptographic node identities.
- Production TLS deployment, rate limiting, replay-resistant signed updates, key management, differential privacy, and secure aggregation are not implemented.
- Federated learning alone does not guarantee privacy. Even an aggregate can reveal information in some settings.

Do not send real sensitive datasets, clinical information, or production model updates to this prototype.

## Secure aggregation development

The staged design, threat model, implementation boundaries, and acceptance criteria are documented in [Secure Aggregation Design Proposal](docs/SECURE_AGGREGATION_DESIGN.md).

An isolated test-only algebra simulator lives in `tensorveil.secure_aggregation_simulator`. It demonstrates pairwise-mask cancellation using caller-supplied deterministic masks and exposes only masked weighted vectors to its aggregation function. It has no key agreement, cryptographic randomness, authentication, dropout recovery, or malicious-client defenses. **It is a teaching/test harness only and must never be used to protect real updates or enabled as a production privacy feature.** Run its tests with `pytest -v tests/test_secure_aggregation_simulator.py`.

**Current status:** an isolated, explicitly insecure test simulator demonstrates pairwise-mask cancellation algebra. It is not connected to the API or coordinator and provides no cryptographic privacy. No secure-aggregation protocol is implemented or enabled.
