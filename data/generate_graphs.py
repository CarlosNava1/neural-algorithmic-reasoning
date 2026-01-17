import numpy as np
from algorithms.dijkstra import dijkstra

def generate_connected_graph(n_nodes=5, max_weight=10):
    adj = np.zeros((n_nodes, n_nodes))

    # Create a random spanning tree (ensures connectivity)
    for i in range(1, n_nodes):
        j = np.random.randint(0, i)
        weight = np.random.randint(1, max_weight)
        adj[i, j] = weight
        adj[j, i] = weight

    # Add extra edges
    for i in range(n_nodes):
        for j in range(n_nodes):
            if i != j and np.random.rand() < 0.3:
                adj[i, j] = np.random.randint(1, max_weight)

    return adj

def generate_dataset(n_samples=1000, n_nodes=5):
    X = []
    y = []

    for _ in range(n_samples):
        graph = generate_connected_graph(n_nodes)
        source = np.random.randint(0, n_nodes)
        dist = dijkstra(graph, source)

        X.append((graph, source))
        y.append(dist)

    return X, y

if __name__ == "__main__":
    X, y = generate_dataset()
    print(f"Generated {len(X)} connected graph samples.")
