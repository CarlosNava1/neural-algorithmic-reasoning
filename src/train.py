import torch
from torch.utils.data import DataLoader
import numpy as np

from data.generate_graphs import generate_dataset
from data.dataset import ShortestPathDataset
from src.models import ShortestPathMLP

def main():
    n_nodes = 5
    X, y = generate_dataset(n_samples=1000, n_nodes=n_nodes)

    dataset = ShortestPathDataset(X, y)
    loader = DataLoader(dataset, batch_size=32, shuffle=True)

    input_dim = n_nodes * n_nodes + n_nodes
    output_dim = n_nodes

    model = ShortestPathMLP(input_dim, output_dim)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = torch.nn.MSELoss()

    epochs = 50
    for epoch in range(epochs):
        total_loss = 0.0
        for x, y_true in loader:
            optimizer.zero_grad()
            y_pred = model(x)
            loss = criterion(y_pred, y_true)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        print(f"Epoch {epoch+1}/{epochs} - Loss: {total_loss:.4f}")

    torch.save(model.state_dict(), "results/shortest_path_mlp.pth")
    print("Model trained and saved.")

if __name__ == "__main__":
    main()
