import numpy as np
import hnswlib
import time
import os


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

DATA_PATH = "data"

K = 10

# HNSW parameters
M = 16
EF_CONSTRUCTION = 200
EF_SEARCH = 200


# --------------------------------------------------
# 2. Load dataset
# --------------------------------------------------

X = np.load(os.path.join(DATA_PATH, "database.npy"))
Q = np.load(os.path.join(DATA_PATH, "queries.npy"))

N, D = X.shape
NUM_QUERIES = len(Q)

print("Dataset information")
print("-------------------")
print(f"Database shape : {X.shape}")
print(f"Query shape    : {Q.shape}")
print(f"Data type      : {X.dtype}")
print(f"Number of vectors: {N}")
print(f"Dimensions       : {D}")


# --------------------------------------------------
# 3. Calculate exact ground truth
# --------------------------------------------------

def exact_search(X, x_norms, query, k=10):

    q_norm = np.sum(query * query)

    # Squared L2 distance:
    # ||x - q||² = ||x||² + ||q||² - 2(x.q)

    distances = x_norms + q_norm - 2 * (X @ query)

    # Avoid tiny negative values due to floating-point errors
    np.maximum(distances, 0, out=distances)

    # Find indices of k smallest distances
    indices = np.argpartition(distances, k - 1)[:k]

    # Sort these k results
    indices = indices[np.argsort(distances[indices])]

    return indices


print("\nCalculating exact ground truth...")

x_norms = np.sum(X * X, axis=1)

ground_truth = np.empty((NUM_QUERIES, K), dtype=np.int64)

for i, query in enumerate(Q):
    ground_truth[i] = exact_search(X, x_norms, query, K)

print("Ground truth calculated.")


# --------------------------------------------------
# 4. Build HNSW index
# --------------------------------------------------

print("\nBuilding HNSW index...")

index = hnswlib.Index(
    space="l2",
    dim=D
)

start = time.perf_counter()

index.init_index(
    max_elements=N,
    ef_construction=EF_CONSTRUCTION,
    M=M
)

# Add all database vectors to the index
index.add_items(X)

build_time = time.perf_counter() - start

print(f"Index construction time: {build_time:.4f} seconds")


# --------------------------------------------------
# 5. Configure search
# --------------------------------------------------

index.set_ef(EF_SEARCH)


# --------------------------------------------------
# 6. Perform ANN search and measure latency
# --------------------------------------------------

print("\nRunning HNSW queries...")

hnsw_results = np.empty((NUM_QUERIES, K), dtype=np.int64)

latencies = []

for i, query in enumerate(Q):

    start = time.perf_counter()

    labels, distances = index.knn_query(
        query.reshape(1, -1),
        k=K
    )

    end = time.perf_counter()

    hnsw_results[i] = labels[0]

    latency_ms = (end - start) * 1000
    latencies.append(latency_ms)


latencies = np.array(latencies)


# --------------------------------------------------
# 7. Calculate Recall@K
# --------------------------------------------------

def calculate_recall(ground_truth, approximate_results):

    recalls = []

    for true_ids, approximate_ids in zip(
        ground_truth,
        approximate_results
    ):

        true_set = set(true_ids)
        approximate_set = set(approximate_ids)

        intersection = true_set.intersection(approximate_set)

        recall = len(intersection) / len(true_set)

        recalls.append(recall)

    return np.mean(recalls)


recall = calculate_recall(
    ground_truth,
    hnsw_results
)


# --------------------------------------------------
# 8. Print performance metrics
# --------------------------------------------------

mean_latency = np.mean(latencies)
p50_latency = np.percentile(latencies, 50)
p95_latency = np.percentile(latencies, 95)
p99_latency = np.percentile(latencies, 99)

throughput = 1000 / mean_latency


print("\n========== HNSW RESULTS ==========")

print(f"Database size       : {N}")
print(f"Dimensions          : {D}")
print(f"K                   : {K}")

print("\nHNSW parameters")
print("-------------------")
print(f"M                   : {M}")
print(f"ef_construction     : {EF_CONSTRUCTION}")
print(f"ef_search           : {EF_SEARCH}")

print("\nPerformance")
print("-------------------")
print(f"Index build time    : {build_time:.4f} seconds")
print(f"Mean latency        : {mean_latency:.4f} ms")
print(f"P50 latency         : {p50_latency:.4f} ms")
print(f"P95 latency         : {p95_latency:.4f} ms")
print(f"P99 latency         : {p99_latency:.4f} ms")
print(f"Throughput          : {throughput:.2f} queries/sec")

print("\nAccuracy")
print("-------------------")
print(f"Recall@{K}           : {recall:.4f}")

print("\nFirst query results")
print("-------------------")
print("HNSW nearest neighbours:", hnsw_results[0])
print("Exact nearest neighbours:", ground_truth[0])

print("\n==================================")