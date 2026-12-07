import numpy as np
import hnswlib
import time
import os

# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

K = 10

M = 16
EF_CONSTRUCTION = 200
EF_SEARCH = 50

THREAD_COUNTS = [1, 2, 4, 8, 16]
REPETITIONS = 5


# --------------------------------------------------
# 2. Load dataset
# --------------------------------------------------

print("Loading dataset...", flush=True)

X = np.load("data/database.npy")
Q = np.load("data/queries.npy")

N, D = X.shape
NUM_QUERIES = len(Q)

print(f"Database vectors: {N}")
print(f"Dimensions: {D}")
print(f"Number of queries: {NUM_QUERIES}")
print(f"Logical CPUs: {os.cpu_count()}")


# --------------------------------------------------
# 3. Build HNSW index
# --------------------------------------------------

print("\nBuilding HNSW index...", flush=True)

index = hnswlib.Index(space="l2", dim=D)

index.init_index(
    max_elements=N,
    M=M,
    ef_construction=EF_CONSTRUCTION
)

start = time.perf_counter()

index.add_items(X)

build_time = time.perf_counter() - start

print(f"Build time: {build_time:.3f} seconds")

index.set_ef(EF_SEARCH)


# --------------------------------------------------
# 4. Warm-up
# --------------------------------------------------

print("\nWarming up...", flush=True)

index.knn_query(Q, k=K, num_threads=1)


# --------------------------------------------------
# 5. Parallel search benchmark
# --------------------------------------------------

results = []

for num_threads in THREAD_COUNTS:

    print(f"\nTesting {num_threads} threads...", flush=True)

    # Warm-up
    index.knn_query(
        Q,
        k=K,
        num_threads=num_threads
    )

    batch_times = []

    for repetition in range(REPETITIONS):

        start = time.perf_counter()

        labels, distances = index.knn_query(
            Q,
            k=K,
            num_threads=num_threads
        )

        elapsed = time.perf_counter() - start

        batch_times.append(elapsed)

        print(
            f"  Repetition {repetition + 1}: "
            f"{elapsed:.6f} seconds",
            flush=True
        )

    batch_time = np.median(batch_times)

    qps = NUM_QUERIES / batch_time

    avg_time_per_query = (
        batch_time / NUM_QUERIES
    ) * 1000

    results.append({
        "threads": num_threads,
        "batch_time": batch_time,
        "avg_query_time_ms": avg_time_per_query,
        "qps": qps
    })


# --------------------------------------------------
# 6. Compare speedup
# --------------------------------------------------

baseline_qps = results[0]["qps"]

print("\n========== CPU PARALLELISM RESULTS ==========")

print(
    f"{'Threads':<12}"
    f"{'Batch Time':<18}"
    f"{'Avg ms/query':<18}"
    f"{'QPS':<15}"
    f"{'Speedup':<12}"
)

for row in results:

    speedup = row["qps"] / baseline_qps

    print(
        f"{row['threads']:<12}"
        f"{row['batch_time']:<18.6f}"
        f"{row['avg_query_time_ms']:<18.4f}"
        f"{row['qps']:<15.2f}"
        f"{speedup:<12.2f}x"
    )

print("\nBenchmark completed!")