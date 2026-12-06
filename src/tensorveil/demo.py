import numpy as np
from tensorveil.client import FederatedClient
from tensorveil.aggregation import aggregate_updates

def create_client(client_id: str, seed: int, samples: int,
                  shift: float) -> FederatedClient:
    rng = np.random.default_rng(seed)
    features = rng.normal(loc=shift, scale=1.0, size=(samples, 3))
    features = np.column_stack([features, np.ones(samples)])

    true_weights = np.array([1.2, -1.0, 0.7, 0.5])
    logits = features @ true_weights
    probabilities = 1.0 / (1.0 + np.exp(-logits))
    labels = rng.binomial(1, probabilities).astype(np.float64)

    return FederatedClient(client_id, features, labels)

def main() -> None:
    clients = [
        create_client("hospital_alpha", 42, 500, 0.0),
        create_client("hospital_beta", 84, 800, 0.3),
    ]
    global_weights = np.zeros(4)

    print("\\n===== TENSORVEIL CORE =====")
    print("Federated learning simulation")

    for round_number in range(1, 21):
        updates = [client.train(global_weights) for client in clients]
        global_weights = aggregate_updates(updates)
        print(f"Round {round_number:02d} | {np.round(global_weights, 4)}")

    print("\\nFederated training completed.")
    print("Final global model:", global_weights)

if __name__ == "__main__":
    main()
