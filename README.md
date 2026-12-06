# TensorVeil

Privacy-preserving AI infrastructure — **Intelligence without exposure.**

## Current capabilities

- Local federated-learning simulation with weighted model aggregation.
- FastAPI dashboard and model-training visualization.
- Development coordinator API for registering independent clients and collecting per-round model updates.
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

## Important security limitations

This is a development coordinator with in-memory state. It is not production-ready: it has no persistent database, TLS deployment configuration, organization identity lifecycle, rate limiting, replay-resistant signed updates, or secure aggregation. Bearer-token authentication protects the development endpoints but does not make model updates private. Federated learning alone does not guarantee privacy. Do not send real sensitive datasets or production model updates to this prototype.
