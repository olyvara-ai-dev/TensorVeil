# TensorVeil

Privacy-preserving AI infrastructure — **Intelligence without exposure.**

## Core prototype

TensorVeil includes a local federated-learning simulation with weighted model aggregation and automated tests.

## Run the dashboard

```bash
python -m pip install -e ".[dev]"
uvicorn tensorveil.web:app --reload --host 0.0.0.0 --port 8000
```

Open port **8000** in the GitHub Codespaces **Ports** tab and choose **Open in Browser**.

The dashboard lets you launch the 20-round local simulation and view model parameter curves.

## Current limitations

This is a development demo. Federated learning alone does not guarantee privacy. Secure aggregation, differential privacy, authenticated independent nodes, and production security controls are not implemented.
