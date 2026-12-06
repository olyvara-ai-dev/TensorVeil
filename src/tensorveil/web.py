from __future__ import annotations

import os
import secrets
from pathlib import Path
from threading import Lock

import numpy as np
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from tensorveil.aggregation import aggregate_updates
from tensorveil.coordinator import Coordinator
from tensorveil.demo import create_client

BASE_DIR = Path(__file__).parent
WEB_DIR = BASE_DIR / "web"

app = FastAPI(title="TensorVeil Dashboard", version="0.2.0")
app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")

_lock = Lock()
_coordinator = Coordinator(\n    parameter_count=4,\n    db_path=os.getenv("TENSORVEIL_DB_PATH", "tensorveil.db"),\n)
_state: dict = {
    "status": "ready",
    "round": 0,
    "total_rounds": 20,
    "weights": [0.0, 0.0, 0.0, 0.0],
    "history": [],
    "clients": [
        {"id": "hospital_alpha", "samples": 500, "status": "Ready"},
        {"id": "hospital_beta", "samples": 800, "status": "Ready"},
    ],
    "privacy": {
        "federated_learning": True,
        "secure_aggregation": False,
        "differential_privacy": False,
    },
}


class NodeRegistration(BaseModel):
    client_id: str = Field(min_length=1, max_length=64, pattern=r"^[a-zA-Z0-9_-]+$")


class NodeUpdate(BaseModel):
    client_id: str = Field(min_length=1, max_length=64)
    round_number: int = Field(ge=1)
    weights: list[float] = Field(min_length=4, max_length=4)
    num_examples: int = Field(ge=1, le=1_000_000)


def require_node_token(authorization: str | None = Header(default=None)) -> None:
    configured_token = os.getenv("TENSORVEIL_NODE_TOKEN")
    if not configured_token:
        raise HTTPException(
            status_code=503,
            detail="Node API is disabled. Configure TENSORVEIL_NODE_TOKEN first.",
        )
    expected = f"Bearer {configured_token}"
    if authorization is None or not secrets.compare_digest(authorization, expected):
        raise HTTPException(status_code=401, detail="Invalid node API credentials")


@app.get("/")
def dashboard() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


@app.get("/api/metrics")
def metrics() -> dict:
    with _lock:
        return dict(_state)


@app.post("/api/train")
def train() -> dict:
    with _lock:
        if _state["status"] == "running":
            return {"message": "Training is already running", **_state}

        clients = [
            create_client("hospital_alpha", 42, 500, 0.0),
            create_client("hospital_beta", 84, 800, 0.3),
        ]
        weights = np.zeros(4)
        history = []

        _state["status"] = "running"
        for round_number in range(1, 21):
            updates = [
                client.train(weights, epochs=5, learning_rate=0.2)
                for client in clients
            ]
            weights = aggregate_updates(updates)
            history.append({
                "round": round_number,
                "weights": np.round(weights, 6).tolist(),
            })

        _state.update({
            "status": "completed",
            "round": 20,
            "weights": np.round(weights, 6).tolist(),
            "history": history,
        })
        return dict(_state)


@app.get("/api/coordinator/state", dependencies=[Depends(require_node_token)])
def coordinator_state() -> dict:
    return _coordinator.snapshot()


@app.post("/api/nodes/register", dependencies=[Depends(require_node_token)])
def register_node(request: NodeRegistration) -> dict:
    try:
        return _coordinator.register(request.client_id)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/api/nodes/update", dependencies=[Depends(require_node_token)])
def submit_node_update(request: NodeUpdate) -> dict:
    try:
        return _coordinator.submit(
            request.client_id,
            request.round_number,
            request.weights,
            request.num_examples,
        )
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
