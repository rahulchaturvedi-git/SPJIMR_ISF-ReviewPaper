"""
clustering.py — UMAP dimensionality reduction + HDBSCAN clustering with auto-tuning.
"""

import numpy as np
import pandas as pd
import pickle
import hashlib
from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import silhouette_score
from typing import Tuple, Optional

CACHE_DIR = Path("cache/clustering")
CACHE_DIR.mkdir(parents=True, exist_ok=True)


# ─── CACHING ──────────────────────────────────────────────────────────────────

def _hash_embeddings(embeddings: np.ndarray) -> str:
    """Generate hash of embeddings for cache verification."""
    return hashlib.md5(embeddings.tobytes()).hexdigest()

def _get_cache_file(emb_hash: str, suffix: str) -> Path:
    """Get cache file path for embeddings hash + suffix."""
    return CACHE_DIR / f"cluster_{emb_hash}_{suffix}.pkl"

def _load_cluster_cache(embeddings: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Load cached UMAP/HDBSCAN if embeddings hash matches. Returns (reduced_nd, reduced_2d, labels, probs) or None."""
    emb_hash = _hash_embeddings(embeddings)
    
    for suffix in ["reduced_nd", "reduced_2d", "labels", "probs"]:
        cache_file = _get_cache_file(emb_hash, suffix)
        if not cache_file.exists():
            return None  # Incomplete cache
    
    try:
        reduced_nd = pickle.load(open(_get_cache_file(emb_hash, "reduced_nd"), "rb"))
        reduced_2d = pickle.load(open(_get_cache_file(emb_hash, "reduced_2d"), "rb"))
        labels = pickle.load(open(_get_cache_file(emb_hash, "labels"), "rb"))
        probs = pickle.load(open(_get_cache_file(emb_hash, "probs"), "rb"))
        print(f"[Cache] Loaded clustering results for embeddings {emb_hash[:8]}...")
        return reduced_nd, reduced_2d, labels, probs
    except Exception as e:
        print(f"[Cache] Failed to load: {e}")
        return None

def _save_cluster_cache(embeddings: np.ndarray, reduced_nd: np.ndarray, reduced_2d: np.ndarray, labels: np.ndarray, probs: np.ndarray) -> None:
    """Save UMAP/HDBSCAN results to cache."""
    emb_hash = _hash_embeddings(embeddings)
    try:
        pickle.dump(reduced_nd, open(_get_cache_file(emb_hash, "reduced_nd"), "wb"))
        pickle.dump(reduced_2d, open(_get_cache_file(emb_hash, "reduced_2d"), "wb"))
        pickle.dump(labels, open(_get_cache_file(emb_hash, "labels"), "wb"))
        pickle.dump(probs, open(_get_cache_file(emb_hash, "probs"), "wb"))
        print(f"[Cache] Saved clustering results for embeddings {emb_hash[:8]}...")
    except Exception as e:
        print(f"[Cache] Failed to save: {e}")


# ─── UMAP ────────────────────────────────────────────────────────────────────

def run_umap(
    embeddings: np.ndarray,
    n_neighbors: int = 15,
    min_dist: float = 0.1,
    n_components: int = 10,
    random_state: int = 42,
) -> np.ndarray:
    """
    Reduce high-dimensional SPECTER2 embeddings via UMAP.
    Uses cosine metric (appropriate for text embeddings).
    """
    import umap

    print(f"[UMAP] Reducing {embeddings.shape} → {n_components}D "
          f"(n_neighbors={n_neighbors}, min_dist={min_dist})")

    reducer = umap.UMAP(
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        n_components=n_components,
        metric="cosine",
        random_state=random_state,
        low_memory=True,
    )
    reduced = reducer.fit_transform(embeddings)
    print(f"[UMAP] Done. Reduced shape: {reduced.shape}")
    return reduced


def run_umap_2d(
    embeddings: np.ndarray,
    n_neighbors: int = 15,
    min_dist: float = 0.1,
    random_state: int = 42,
) -> np.ndarray:
    """Generate 2D UMAP for visualization only."""
    import umap

    reducer = umap.UMAP(
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        n_components=2,
        metric="cosine",
        random_state=random_state,
        low_memory=True,
    )
    return reducer.fit_transform(embeddings)


# ─── HDBSCAN ─────────────────────────────────────────────────────────────────

def run_hdbscan(
    reduced: np.ndarray,
    min_cluster_size: int = 10,
    max_cluster_size: int = 60,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Run HDBSCAN on UMAP-reduced embeddings.
    Returns (labels, probabilities).
    Noise points (label=-1) are tracked but not used in clustering.
    """
    import hdbscan

    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size,
        max_cluster_size=max_cluster_size,
        metric="euclidean",
        cluster_selection_method="eom",
        prediction_data=True,
    )
    labels = clusterer.fit_predict(reduced)
    probabilities = clusterer.probabilities_

    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise = np.sum(labels == -1)
    print(f"[HDBSCAN] Clusters: {n_clusters}, Noise: {n_noise}, "
          f"min_cluster_size={min_cluster_size}")

    return labels, probabilities, clusterer


# ─── AUTO-TUNING LOOP ────────────────────────────────────────────────────────

def auto_cluster(
    embeddings: np.ndarray,
    target_min: int = 15,
    target_max: int = 30,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Automatically tune UMAP + HDBSCAN to achieve between target_min and target_max clusters.
    Results are cached and reloaded if embeddings hash matches.

    Strategy:
    - If too many clusters (>30): merge by centroid similarity
    - If too few clusters (<15): reduce min_cluster_size or tune UMAP

    Returns:
        (reduced_nd, reduced_2d, labels, probabilities)
    """
    # Check cache first
    cached = _load_cluster_cache(embeddings)
    if cached is not None:
        return cached
    
    # Initial attempt
    umap_params = dict(n_neighbors=15, min_dist=0.1, n_components=10)
    hdbscan_params = dict(min_cluster_size=10, max_cluster_size=60)

    reduced_nd = run_umap(embeddings, **umap_params, random_state=random_state)
    reduced_2d = run_umap_2d(embeddings, n_neighbors=umap_params["n_neighbors"],
                              min_dist=umap_params["min_dist"], random_state=random_state)

    labels, probs, clusterer = run_hdbscan(reduced_nd, **hdbscan_params)
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)

    # Retry loop: too few clusters → reduce min_cluster_size
    attempts = 0
    while n_clusters < target_min and attempts < 5:
        hdbscan_params["min_cluster_size"] = max(5, hdbscan_params["min_cluster_size"] - 5)
        print(f"[AutoCluster] Too few clusters ({n_clusters}). "
              f"Trying min_cluster_size={hdbscan_params['min_cluster_size']}")
        labels, probs, clusterer = run_hdbscan(reduced_nd, **hdbscan_params)
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        attempts += 1

    # If still too few, also tune UMAP
    if n_clusters < target_min:
        umap_params["n_neighbors"] = 15
        umap_params["min_dist"] = 0.0
        print(f"[AutoCluster] Still too few. Retuning UMAP (n_neighbors=15, min_dist=0.0)")
        reduced_nd = run_umap(embeddings, **umap_params, random_state=random_state)
        reduced_2d = run_umap_2d(embeddings, n_neighbors=15, min_dist=0.0, random_state=random_state)
        hdbscan_params["min_cluster_size"] = 10
        labels, probs, clusterer = run_hdbscan(reduced_nd, **hdbscan_params)
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)

    # Too many clusters → merge by centroid similarity
    if n_clusters > target_max:
        print(f"[AutoCluster] Too many clusters ({n_clusters}). Merging by centroid similarity...")
        labels = _merge_clusters_by_centroid(reduced_nd, labels, target_max)
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)

    print(f"[AutoCluster] Final cluster count: {n_clusters}")
    
    # Save to cache before returning
    _save_cluster_cache(embeddings, reduced_nd, reduced_2d, labels, probs)
    
    return reduced_nd, reduced_2d, labels, probs


def _merge_clusters_by_centroid(
    reduced: np.ndarray,
    labels: np.ndarray,
    target_max: int,
) -> np.ndarray:
    """
    Iteratively merge the two most similar clusters (by centroid cosine similarity)
    until n_clusters <= target_max.
    """
    from sklearn.metrics.pairwise import cosine_similarity as cos_sim

    labels = labels.copy()
    cluster_ids = sorted(set(labels) - {-1})

    while len(cluster_ids) > target_max:
        # Compute centroids
        centroids = {c: reduced[labels == c].mean(axis=0) for c in cluster_ids}
        centroid_matrix = np.array([centroids[c] for c in cluster_ids])

        sim = cos_sim(centroid_matrix)
        np.fill_diagonal(sim, -1)  # ignore self-similarity

        idx = np.unravel_index(np.argmax(sim), sim.shape)
        ci, cj = cluster_ids[idx[0]], cluster_ids[idx[1]]

        # Merge cj into ci
        labels[labels == cj] = ci
        cluster_ids = sorted(set(labels) - {-1})

    return labels


# ─── TOP PAPERS PER CLUSTER ──────────────────────────────────────────────────

def get_top_papers(
    df: pd.DataFrame,
    reduced: np.ndarray,
    labels: np.ndarray,
    probs: np.ndarray,
    top_n: int = 3,
) -> dict:
    """
    For each cluster, select top_n papers by:
    1. Highest HDBSCAN membership probability (if available & meaningful)
    2. Closest to cluster centroid (Euclidean distance)

    Returns:
        dict mapping cluster_id → list of {'doi': ..., 'title': ..., 'distance': ...}
    """
    cluster_ids = sorted(set(labels) - {-1})
    top_papers = {}

    for cid in cluster_ids:
        mask = labels == cid
        idx = np.where(mask)[0]

        cluster_reduced = reduced[mask]
        centroid = cluster_reduced.mean(axis=0)
        distances = np.linalg.norm(cluster_reduced - centroid, axis=1)

        # Sort by distance ascending (closest first)
        sorted_idx = idx[np.argsort(distances)]
        top_idx = sorted_idx[:top_n]

        top_papers[cid] = [
            {
                "doi": df.iloc[i]["DOI"],
                "title": df.iloc[i]["Title"],
                "abstract": df.iloc[i]["Abstract"],
                "distance": distances[np.where(idx == i)[0][0]],
            }
            for i in top_idx
        ]

    return top_papers


# ─── METRICS ─────────────────────────────────────────────────────────────────

def compute_silhouette(reduced: np.ndarray, labels: np.ndarray) -> float:
    """Silhouette score on non-noise points."""
    mask = labels != -1
    if mask.sum() < 2 or len(set(labels[mask])) < 2:
        return 0.0
    try:
        score = silhouette_score(reduced[mask], labels[mask], metric="euclidean")
        return float(score)
    except Exception:
        return 0.0


def compute_cluster_coherence(
    embeddings: np.ndarray,
    labels: np.ndarray,
) -> dict:
    """
    Average cosine similarity of each paper to its cluster centroid.
    Returns dict: cluster_id → coherence_score
    """
    cluster_ids = sorted(set(labels) - {-1})
    coherence = {}

    for cid in cluster_ids:
        mask = labels == cid
        cluster_emb = embeddings[mask]
        centroid = cluster_emb.mean(axis=0, keepdims=True)
        sims = cosine_similarity(cluster_emb, centroid).flatten()
        coherence[cid] = float(sims.mean())

    return coherence
