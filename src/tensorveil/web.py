from __future__ import annotations

from pathlib import Path
from threading import Lock

import numpy as np
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from tensorveil.aggregation import aggregate_updates
from tensorveil.demo import create_client

BASE_DIR = Path(__file__).parent
WEB_DIR = BASE_DIR / "web"

app = FastAPI(title="TensorVeil Dashboard", version="0.1.0")
app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")

_lock = Lock()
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
            updates = [client.train(weights, epochs=5, learning_rate=0.2)
                       for client in clients]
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
