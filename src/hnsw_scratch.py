import heapq
import math
import random
import time
 
import numpy as np
 
 
class HNSW:
    """
    Minimal HNSW (Malkov & Yashunin, 2018), squared-L2 distance.
 
    Parameters
    ----------
    M               : max neighbors per node on layers >= 1 (layer 0 allows 2*M)
    ef_construction : size of the dynamic candidate list while building
    ef_search       : size of the dynamic candidate list while querying
    use_heuristic   : True -> Algorithm 4 (diverse neighbor pruning),
                      False -> simply keep the M closest
    """
 
    def __init__(self, dim, max_elements, M=16, ef_construction=200,
                 ef_search=50, use_heuristic=True, seed=42):
        self.dim = dim
        self.M = M
        self.M_max = M            # max degree on upper layers
        self.M_max0 = 2 * M       # max degree on layer 0
        self.ef_construction = ef_construction
        self.ef_search = ef_search
        self.use_heuristic = use_heuristic
        self.mL = 1.0 / math.log(M)   # level normalization factor
 
        self.data = np.zeros((max_elements, dim), dtype=np.float32)
        self.links = []           # links[node][level] -> list of neighbor ids
        self.count = 0
        self.entry_point = -1
        self.max_level = -1
        self.rng = random.Random(seed)
 
    # ------------------------------------------------------------------
    # Distance helpers
    # ------------------------------------------------------------------
    def _dists(self, q, ids):
        """Squared L2 from vector q to many stored nodes (vectorized)."""
        diff = self.data[ids] - q
        return np.einsum("ij,ij->i", diff, diff)
 
    def _random_level(self):
        # floor(-ln(U) * mL), U in (0, 1]
        return int(-math.log(1.0 - self.rng.random()) * self.mL)
 
    # ------------------------------------------------------------------
    # Core: search within ONE layer
    #   candidates : min-heap  (closest first)  -> nodes still to expand
    #   results    : max-heap  (farthest first) -> best ef found so far
    # ------------------------------------------------------------------
    def _search_layer(self, q, entry_points, ef, level):
        visited = {n for _, n in entry_points}
        candidates = list(entry_points)
        heapq.heapify(candidates)
        results = [(-d, n) for d, n in entry_points]
        heapq.heapify(results)
 
        while candidates:
            d_c, c = heapq.heappop(candidates)
            # Stop: closest unexpanded candidate is worse than worst result
            if d_c > -results[0][0]:
                break
 
            neighbors = [n for n in self.links[c][level] if n not in visited]
            if not neighbors:
                continue
            visited.update(neighbors)
 
            for n, d in zip(neighbors, self._dists(q, neighbors)):
                d = float(d)
                if len(results) < ef or d < -results[0][0]:
                    heapq.heappush(candidates, (d, n))
                    heapq.heappush(results, (-d, n))
                    if len(results) > ef:
                        heapq.heappop(results)   # drop the farthest
 
        return sorted((-nd, n) for nd, n in results)   # ascending by distance
 
    # ------------------------------------------------------------------
    # Neighbor selection / pruning
    # ------------------------------------------------------------------
    def _select_simple(self, candidates, m):
        return candidates[:m]       # candidates are sorted ascending
 
    def _select_heuristic(self, candidates, m):
        """
        Algorithm 4: keep candidate e only if it is closer to the query than
        to every already-selected neighbor. This spreads edges in different
        directions instead of clustering them, which keeps the graph
        navigable across clusters.
        """
        selected, discarded = [], []
        for d_e, e in candidates:
            if len(selected) >= m:
                break
            if selected:
                ids = [s for _, s in selected]
                d_to_sel = self._dists(self.data[e], ids)
                if np.any(d_to_sel < d_e):
                    discarded.append((d_e, e))
                    continue
            selected.append((d_e, e))
 
        # keepPrunedConnections: top up with the closest discarded ones
        for item in discarded:
            if len(selected) >= m:
                break
            selected.append(item)
        return selected
 
    def _select(self, candidates, m):
        if self.use_heuristic:
            return self._select_heuristic(candidates, m)
        return self._select_simple(candidates, m)
 
    # ------------------------------------------------------------------
    # Insertion
    # ------------------------------------------------------------------
    def add(self, vec):
        q_id = self.count
        self.data[q_id] = vec
        q = self.data[q_id]
        self.count += 1
 
        level = self._random_level()
        self.links.append([[] for _ in range(level + 1)])
 
        # First element
        if self.entry_point == -1:
            self.entry_point, self.max_level = q_id, level
            return q_id
 
        ep = [(float(self._dists(q, [self.entry_point])[0]), self.entry_point)]
 
        # Phase 1: greedy descent (ef=1) through layers above the new node's level
        for lc in range(self.max_level, level, -1):
            ep = self._search_layer(q, ep, ef=1, level=lc)[:1]
 
        # Phase 2: from min(max_level, level) down to 0, search with
        # ef_construction, pick neighbors, connect bidirectionally, prune.
        for lc in range(min(self.max_level, level), -1, -1):
            W = self._search_layer(q, ep, self.ef_construction, lc)
            neighbors = self._select(W, self.M)
            self.links[q_id][lc] = [n for _, n in neighbors]
 
            m_max = self.M_max0 if lc == 0 else self.M_max
            for _, n in neighbors:
                self.links[n][lc].append(q_id)
                # Prune neighbor if it exceeded its max degree
                if len(self.links[n][lc]) > m_max:
                    conn = self.links[n][lc]
                    d = self._dists(self.data[n], conn)
                    cand = sorted(zip(d.tolist(), conn))
                    self.links[n][lc] = [x for _, x in self._select(cand, m_max)]
 
            ep = W   # best results of this layer seed the next layer down
 
        if level > self.max_level:
            self.max_level, self.entry_point = level, q_id
        return q_id
 
    def add_items(self, X):
        for v in X:
            self.add(v)
 
    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------
    def search(self, q, k=10, ef_search=None):
        ef = max(ef_search or self.ef_search, k)
        q = np.asarray(q, dtype=np.float32)
        ep = [(float(self._dists(q, [self.entry_point])[0]), self.entry_point)]
 
        for lc in range(self.max_level, 0, -1):
            ep = self._search_layer(q, ep, ef=1, level=lc)[:1]
 
        W = self._search_layer(q, ep, ef, level=0)[:k]
        return [n for _, n in W], [d for d, _ in W]
 
 
# ----------------------------------------------------------------------
# Test: recall@k vs brute force
# ----------------------------------------------------------------------
if __name__ == "__main__":
    rng = np.random.default_rng(0)
    N, D, NQ, K = 5000, 32, 200, 10
    X = rng.standard_normal((N, D)).astype(np.float32)
    Q = rng.standard_normal((NQ, D)).astype(np.float32)
 
    # Ground truth
    d2 = (Q**2).sum(1)[:, None] - 2 * Q @ X.T + (X**2).sum(1)[None, :]
    gt = np.argsort(d2, axis=1)[:, :K]
 
    for heuristic in (True, False):
        index = HNSW(D, N, M=16, ef_construction=100, use_heuristic=heuristic)
        t = time.perf_counter()
        index.add_items(X)
        print(f"\nheuristic={heuristic}  build: {time.perf_counter() - t:.2f}s  "
              f"max_level={index.max_level}")
 
        for ef in (10, 20, 50, 100, 200):
            t = time.perf_counter()
            hits = 0
            for i in range(NQ):
                labels, _ = index.search(Q[i], K, ef_search=ef)
                hits += len(set(labels) & set(gt[i]))
            el = time.perf_counter() - t
            print(f"  ef_search={ef:<4} recall@{K}={hits / (NQ * K):.3f}  "
                  f"QPS={NQ / el:,.0f}")
 