import heapq

graph = {
    'A': ['B', 'C'],
    'B': ['D', 'E'],
    'C': ['F'],
    'D': [],
    'E': [],
    'F': []
}

distances = {
    'A': 10,
    'B': 7,
    'C': 8,
    'D': 2,
    'E': 5,
    'F': 1
}


def graph_search(graph, distances, entry_point, ef):

    # 1. Candidate queue (min-heap)
    candidates = []

    # 2. Best discovered results (max-heap)
    results = []

    # 3. Track visited nodes
    visited = set()

    # Initialise with entry point
    start_dist = distances[entry_point]

    heapq.heappush(candidates, (start_dist, entry_point))
    heapq.heappush(results, (-start_dist, entry_point))

    visited.add(entry_point)

    # Main search loop
    while candidates:

        # Get closest unexplored candidate
        current_dist, current_node = heapq.heappop(candidates)

        # Check stopping condition
        worst_result_dist = -results[0][0]

        if current_dist > worst_result_dist:
            break

        # Explore neighbours
        for neighbour in graph[current_node]:

            if neighbour in visited:
                continue

            visited.add(neighbour)

            neighbour_dist = distances[neighbour]

            # Check whether neighbour can improve results
            worst_result_dist = -results[0][0]

            if len(results) < ef or neighbour_dist < worst_result_dist:

                # Add to candidate queue
                heapq.heappush(
                    candidates,
                    (neighbour_dist, neighbour)
                )

                # Add to result set
                heapq.heappush(
                    results,
                    (-neighbour_dist, neighbour)
                )

                # Maintain only best ef results
                if len(results) > ef:
                    heapq.heappop(results)

    # Extract results in increasing distance order
    final_results = sorted(
        [(-dist, node) for dist, node in results]
    )

    return final_results


# Execute search
answer = graph_search(graph, distances, 'A', ef=3)

print("Nearest neighbours:")

for distance, node in answer:
    print(f"Node: {node}, Distance: {distance}")