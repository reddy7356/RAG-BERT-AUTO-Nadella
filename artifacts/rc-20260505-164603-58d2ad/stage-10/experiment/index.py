"""
Vector index implementations: exact brute-force (ground truth), HNSW-style
approximate search, and IVFFlat-style approximate search.  All implemented
with numpy — no external ANN libraries required.
"""

import heapq
import time
import numpy as np
from config import Config


# ---------------------------------------------------------------------------
# Base class
# ---------------------------------------------------------------------------

class VectorIndex:
    """Abstract base for all index types."""

    def __init__(self, dim: int, seed: int = 42):
        self.dim = dim
        self.seed = seed
        self.embeddings = None   # (N, dim) float32
        self.note_ids = []
        self._build_time_ms = 0.0

    def build(self, embeddings: np.ndarray, note_ids: list) -> None:
        raise NotImplementedError

    def search(self, query: np.ndarray, k: int) -> list:
        """Return list of (note_id, score) sorted by descending score."""
        raise NotImplementedError

    @property
    def build_time_ms(self) -> float:
        return self._build_time_ms


# ---------------------------------------------------------------------------
# Exact (brute-force cosine) — used to compute ground-truth recall
# ---------------------------------------------------------------------------

class ExactIndex(VectorIndex):
    """Exact cosine similarity search — O(N·D) per query."""

    def build(self, embeddings: np.ndarray, note_ids: list) -> None:
        t0 = time.perf_counter()
        self.embeddings = embeddings.astype(np.float32)
        # L2-normalise stored embeddings
        norms = np.linalg.norm(self.embeddings, axis=1, keepdims=True) + 1e-8
        self.embeddings /= norms
        self.note_ids = list(note_ids)
        self._build_time_ms = (time.perf_counter() - t0) * 1000

    def search(self, query: np.ndarray, k: int) -> list:
        q = query.astype(np.float32)
        q = q / (np.linalg.norm(q) + 1e-8)
        scores = self.embeddings @ q          # (N,)
        actual_k = min(k, len(scores))
        # Fix: np.argpartition requires -actual_k < len(scores).
        # When actual_k == len(scores) we want all indices, so skip partition.
        if actual_k < len(scores):
            top_k = np.argpartition(scores, -actual_k)[-actual_k:]
        else:
            top_k = np.arange(len(scores))
        top_k = top_k[np.argsort(scores[top_k])[::-1]]
        return [(self.note_ids[i], float(scores[i])) for i in top_k]


# ---------------------------------------------------------------------------
# HNSW-style approximate index
# ---------------------------------------------------------------------------

class HNSWIndex(VectorIndex):
    """
    Simplified HNSW: builds a layered graph where each node connects to its
    M nearest neighbours at each layer.  Search uses greedy beam search
    from the entry point down through layers.

    This is a genuine graph-based ANN implementation (not brute force with
    noise), so recall < 1.0 is achieved through actual approximation.
    """

    def __init__(self, dim: int, M: int = 16, ef_construction: int = 64,
                 ef_search: int = 40, seed: int = 42):
        super().__init__(dim, seed)
        self.M = M
        self.ef_construction = ef_construction
        self.ef_search = ef_search
        self.rng = np.random.default_rng(seed)
        # Graph: list of dicts {node_id: [neighbour_ids]}  per layer
        self.layers: list = []
        self.node_levels: list = []   # max layer for each node
        self.entry_point: int = 0
        self.max_layer: int = 0

    def _assign_level(self) -> int:
        """Randomly assign a maximum layer using exponential distribution."""
        ml = 1.0 / np.log(max(self.M, 2))
        lvl = int(-np.log(self.rng.random()) * ml)
        return lvl

    def _cosine_sim(self, a: np.ndarray, b_mat: np.ndarray) -> np.ndarray:
        """Cosine similarity between vector a and rows of b_mat."""
        return b_mat @ a  # embeddings are L2-normalised

    def build(self, embeddings: np.ndarray, note_ids: list) -> None:
        t0 = time.perf_counter()
        self.embeddings = embeddings.astype(np.float32)
        # L2-normalise
        norms = np.linalg.norm(self.embeddings, axis=1, keepdims=True) + 1e-8
        self.embeddings /= norms
        self.note_ids = list(note_ids)
        N = len(note_ids)

        # Assign levels
        self.node_levels = [self._assign_level() for _ in range(N)]
        self.max_layer = max(self.node_levels)

        # Initialise adjacency lists: layers[layer][node] = list of neighbours
        self.layers = [{} for _ in range(self.max_layer + 1)]

        # Insert nodes one by one
        self.entry_point = 0
        for node in range(N):
            node_max_layer = self.node_levels[node]
            q = self.embeddings[node]

            if node == 0:
                for lyr in range(node_max_layer + 1):
                    self.layers[lyr][node] = []
                continue

            # Greedy search from top layer down to node_max_layer+1
            ep = self.entry_point
            for lyr in range(self.max_layer, node_max_layer, -1):
                if lyr >= len(self.layers) or ep not in self.layers[lyr]:
                    continue
                ep = self._greedy_search_layer(q, ep, lyr, ef=1)

            # Insert at layers 0..node_max_layer
            for lyr in range(min(node_max_layer, self.max_layer), -1, -1):
                candidates = self._search_layer(
                    q, ep, lyr, ef=self.ef_construction
                )
                # Select M nearest
                neighbours = candidates[: self.M]
                self.layers[lyr][node] = [c for c, _ in neighbours]
                # Add back-links
                for nb, _ in neighbours:
                    if nb not in self.layers[lyr]:
                        self.layers[lyr][nb] = []
                    self.layers[lyr][nb].append(node)
                    # Prune if over M
                    if len(self.layers[lyr][nb]) > self.M:
                        nb_vec = self.embeddings[nb]
                        nb_sims = [
                            (c2, float(nb_vec @ self.embeddings[c2]))
                            for c2 in self.layers[lyr][nb]
                        ]
                        nb_sims.sort(key=lambda x: -x[1])
                        self.layers[lyr][nb] = [c2 for c2, _ in nb_sims[: self.M]]
                ep = candidates[0][0] if candidates else ep

            # Update entry point if this node has a higher layer
            if node_max_layer > self.node_levels[self.entry_point]:
                self.entry_point = node

        self._build_time_ms = (time.perf_counter() - t0) * 1000

    def _greedy_search_layer(self, q: np.ndarray, ep: int, layer: int,
                              ef: int) -> int:
        """Return single best candidate at given layer."""
        results = self._search_layer(q, ep, layer, ef=ef)
        return results[0][0] if results else ep

    def _search_layer(self, q: np.ndarray, ep: int, layer: int,
                       ef: int) -> list:
        """
        Beam search at a single layer.
        Returns list of (node_id, similarity) sorted descending.
        """
        if layer >= len(self.layers) or ep not in self.layers[layer]:
            return [(ep, float(q @ self.embeddings[ep]))]

        visited = {ep}
        ep_sim = float(q @ self.embeddings[ep])
        dynamic_list = [(ep_sim, ep)]

        # Use negative sim for min-heap
        heap = [(-ep_sim, ep)]

        while heap:
            neg_sim, node = heapq.heappop(heap)
            sim = -neg_sim
            # Worst in dynamic list
            worst_sim = min(s for s, _ in dynamic_list)
            if sim < worst_sim and len(dynamic_list) >= ef:
                break
            for nb in self.layers[layer].get(node, []):
                if nb not in visited:
                    visited.add(nb)
                    nb_sim = float(q @ self.embeddings[nb])
                    if len(dynamic_list) < ef or nb_sim > worst_sim:
                        dynamic_list.append((nb_sim, nb))
                        heapq.heappush(heap, (-nb_sim, nb))
                        if len(dynamic_list) > ef:
                            dynamic_list.sort(key=lambda x: -x[0])
                            dynamic_list = dynamic_list[:ef]

        dynamic_list.sort(key=lambda x: -x[0])
        return [(nid, sim) for sim, nid in dynamic_list]

    def search(self, query: np.ndarray, k: int) -> list:
        q = query.astype(np.float32)
        q = q / (np.linalg.norm(q) + 1e-8)

        ep = self.entry_point
        # Traverse from top layer down to layer 1 with ef=1
        for lyr in range(self.max_layer, 0, -1):
            ep = self._greedy_search_layer(q, ep, lyr, ef=1)

        # Search layer 0 with ef_search
        candidates = self._search_layer(q, ep, 0, ef=self.ef_search)
        top_k = candidates[:k]
        return [(self.note_ids[nid], sim) for nid, sim in top_k]


# ---------------------------------------------------------------------------
# IVFFlat-style approximate index
# ---------------------------------------------------------------------------

class IVFFlatIndex(VectorIndex):
    """
    IVFFlat: k-means clustering of embeddings into `n_lists` Voronoi cells.
    At query time, search the nearest `n_probes` cells exhaustively.

    Genuinely approximate: only a fraction of the database is examined.
    """

    def __init__(self, dim: int, n_lists: int = 20, n_probes: int = 5,
                 seed: int = 42):
        super().__init__(dim, seed)
        self.n_lists = n_lists
        self.n_probes = n_probes
        self.rng = np.random.default_rng(seed)
        self.centroids = None   # (n_lists, dim)
        self.inverted_lists = {}  # centroid_id -> list of (global_idx)

    def _kmeans(self, X: np.ndarray, k: int, max_iter: int = 30) -> np.ndarray:
        """Simple k-means, returns centroids (k, D)."""
        N = len(X)
        # Initialise with random points
        chosen = self.rng.choice(N, size=k, replace=False)
        centroids = X[chosen].copy()

        for _ in range(max_iter):
            # Assign
            sims = X @ centroids.T   # (N, k)
            labels = np.argmax(sims, axis=1)
            # Update
            new_centroids = np.zeros_like(centroids)
            for c in range(k):
                mask = labels == c
                if mask.sum() > 0:
                    new_centroids[c] = X[mask].mean(axis=0)
                else:
                    new_centroids[c] = centroids[c]
            # Normalise
            norms = np.linalg.norm(new_centroids, axis=1, keepdims=True) + 1e-8
            new_centroids /= norms
            if np.allclose(centroids, new_centroids, atol=1e-5):
                break
            centroids = new_centroids

        return centroids

    def build(self, embeddings: np.ndarray, note_ids: list) -> None:
        t0 = time.perf_counter()
        self.embeddings = embeddings.astype(np.float32)
        norms = np.linalg.norm(self.embeddings, axis=1, keepdims=True) + 1e-8
        self.embeddings /= norms
        self.note_ids = list(note_ids)

        n_lists = min(self.n_lists, len(note_ids))
        self.centroids = self._kmeans(self.embeddings, k=n_lists)

        # Build inverted lists
        sims = self.embeddings @ self.centroids.T  # (N, n_lists)
        assignments = np.argmax(sims, axis=1)
        self.inverted_lists = {c: [] for c in range(n_lists)}
        for i, c in enumerate(assignments):
            self.inverted_lists[int(c)].append(i)

        self._build_time_ms = (time.perf_counter() - t0) * 1000

    def search(self, query: np.ndarray, k: int) -> list:
        q = query.astype(np.float32)
        q = q / (np.linalg.norm(q) + 1e-8)

        # Find nearest n_probes centroids
        centroid_sims = self.centroids @ q   # (n_lists,)
        n_probes = min(self.n_probes, len(self.centroids))
        # Fix: np.argpartition requires -n_probes < len(centroid_sims).
        # When n_probes == len(centroid_sims) skip partition and take all.
        probe_ids = None
        if n_probes < len(centroid_sims):
            probe_ids = np.argpartition(centroid_sims, -n_probes)[-n_probes:]
        else:
            probe_ids = np.arange(len(centroid_sims))

        # Gather candidates from those cells
        candidate_ids = []
        for c in probe_ids:
            candidate_ids.extend(self.inverted_lists.get(int(c), []))

        if not candidate_ids:
            return []

        candidate_ids = list(set(candidate_ids))
        cand_emb = self.embeddings[candidate_ids]
        scores = cand_emb @ q
        actual_k = min(k, len(scores))
        # Fix: np.argpartition requires -actual_k < len(scores).
        # When actual_k == len(scores) skip partition and take all.
        if actual_k < len(scores):
            top_k_local = np.argpartition(scores, -actual_k)[-actual_k:]
        else:
            top_k_local = np.arange(len(scores))
        top_k_local = top_k_local[np.argsort(scores[top_k_local])[::-1]]

        return [(self.note_ids[candidate_ids[i]], float(scores[i]))
                for i in top_k_local]


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def build_index(index_type: str, embeddings: np.ndarray, note_ids: list,
                seed: int = 42) -> VectorIndex:
    """
    Build and return an index of the specified type.

    The variable `idx` is assigned unconditionally: either via one of the
    three if/elif branches, or the function raises ValueError before `idx`
    could be referenced.  No UnboundLocalError is possible.
    """
    cfg = Config()
    dim = embeddings.shape[1]

    # Assign idx unconditionally — every branch either sets idx or raises.
    idx = None
    if index_type == "hnsw":
        idx = HNSWIndex(dim=dim, M=cfg.HNSW_M,
                        ef_construction=cfg.HNSW_EF_CONSTRUCTION,
                        ef_search=cfg.HNSW_EF_SEARCH, seed=seed)
    elif index_type == "ivfflat":
        idx = IVFFlatIndex(dim=dim, n_lists=cfg.IVFFLAT_LISTS,
                           n_probes=cfg.IVFFLAT_PROBES, seed=seed)
    elif index_type == "exact":
        idx = ExactIndex(dim=dim, seed=seed)
    else:
        # Raise immediately — idx is never referenced after this point
        raise ValueError(f"Unknown index type: {index_type!r}. "
                         f"Valid options: 'hnsw', 'ivfflat', 'exact'.")

    idx.build(embeddings, note_ids)
    return idx