import heapq
import numpy as np

def dijkstra(adj_matrix, source):
    n = adj_matrix.shape[0]
    dist = np.full(n, np.inf)
    dist[source] = 0

    visited = [False] * n
    pq = [(0, source)]

    while pq:
        current_dist, u = heapq.heappop(pq)

        if visited[u]:
            continue

        visited[u] = True

        for v in range(n):
            weight = adj_matrix[u, v]
            if weight > 0 and not visited[v]:
                new_dist = current_dist + weight
                if new_dist < dist[v]:
                    dist[v] = new_dist
                    heapq.heappush(pq, (new_dist, v))

    return dist
