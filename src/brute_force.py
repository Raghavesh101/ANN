import numpy as np
import time


def brute_force_search(X, x_norms, query, k=10):

    """
    X: Database matrix (N, D)
    query: Query vector (D,)
    k: Number of nearest neighbours
    """

    # Step 1: Calculate squared L2 distances

    q_norm = np.sum(query * query)

    distances = x_norms + q_norm - 2 * (X @ query)

    # Handle small floating-point errors
    np.maximum(distances, 0, out=distances)

    # Step 2: Find indices of k smallest distances
    indices = np.argpartition(distances, k - 1)[:k]

    # Step 3: Sort these k candidates
    indices = indices[np.argsort(distances[indices])]

    return indices, distances[indices]


if __name__ == "__main__":

    # Load data
    X = np.load("data/database.npy")
    Q = np.load("data/queries.npy")

    K = 10

    # Warm-up
    brute_force_search(X, Q[0], K)

    latencies = []

    # Search all queries
    for query in Q:

        start = time.perf_counter()

        indices, distances = brute_force_search(X, x_norms, query, K)

        end = time.perf_counter()

        latencies.append((end - start) * 1000)

    latencies = np.array(latencies)

    print("\nBRUTE FORCE RESULTS")
    print("-------------------")

    print("Database size:", len(X))
    print("Dimensions:", X.shape[1])
    print("K:", K)

    print("Average latency:",
          np.mean(latencies), "ms")

    print("P50 latency:",
          np.percentile(latencies, 50), "ms")

    print("P95 latency:",
          np.percentile(latencies, 95), "ms")

    print("P99 latency:",
          np.percentile(latencies, 99), "ms")

    print("Throughput:",
          1000 / np.mean(latencies), "queries/sec")

    print("\nTop 10 results for first query:")

    for idx, dist in zip(indices, distances):
        print(f"Vector ID: {idx}, Distance: {dist:.4f}")
