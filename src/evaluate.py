import torch
import numpy as np

from data.generate_graphs import generate_dataset
from data.dataset import ShortestPathDataset
from src.models import ShortestPathMLP

def evaluate(n_nodes_train=5, n_nodes_test=7):
    # Load trained model
    input_dim = n_nodes_train * n_nodes_train + n_nodes_train
    output_dim = n_nodes_train

    model = ShortestPathMLP(input_dim, output_dim)
    model.load_state_dict(torch.load("results/shortest_path_mlp.pth"))
    model.eval()

    # Generate test data (larger graphs)
    X_test, y_test = generate_dataset(n_samples=200, n_nodes=n_nodes_test)

    errors = []

    for (graph, source), y_true in zip(X_test, y_test):
        # Prepare input
        graph_flat = graph.flatten()
        source_onehot = np.zeros(n_nodes_test)
        source_onehot[source] = 1.0

        x = np.concatenate([graph_flat, source_onehot])

        # ⚠️ Truncate to training size (intentional mismatch)
        x = x[:input_dim]
        y_true = y_true[:output_dim]

        with torch.no_grad():
            y_pred = model(torch.tensor(x, dtype=torch.float32))

        error = torch.mean((y_pred - torch.tensor(y_true)) ** 2).item()
        errors.append(error)

    print(f"Mean MSE on larger graphs: {np.mean(errors):.2f}")

if __name__ == "__main__":
    evaluate()
