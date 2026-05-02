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
    return hashlib.md5(embeddings.tobytes()).hexdigest()

def _get_cache_file(emb_hash: str, suffix: str) -> Path:
    return CACHE_DIR / f"cluster_{emb_hash}_{suffix}.pkl"

def _load_cluster_cache(embeddings: np.ndarray):
    emb_hash = _hash_embeddings(embeddings)
    for suffix in ["reduced_nd", "reduced_2d", "labels", "probs"]:
        if not _get_cache_file(emb_hash, suffix).exists():
            return None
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

def _save_cluster_cache(embeddings, reduced_nd, reduced_2d, labels, probs):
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

def run_umap(embeddings, n_neighbors=15, min_dist=0.1, n_components=10, random_state=42):
    """Reduce high-dimensional SPECTER2 embeddings via UMAP (cosine metric)."""
    import umap
    print(f"[UMAP] Reducing {embeddings.shape} → {n_components}D "
          f"(n_neighbors={n_neighbors}, min_dist={min_dist})")
    reducer = umap.UMAP(
        n_neighbors=n_neighbors, min_dist=min_dist, n_components=n_components,
        metric="cosine", random_state=random_state, low_memory=True,
    )
    reduced = reducer.fit_transform(embeddings)
    print(f"[UMAP] Done. Reduced shape: {reduced.shape}")
    return reduced


def run_umap_2d(embeddings, n_neighbors=15, min_dist=0.1, random_state=42):
    """Generate 2D UMAP for visualization only."""
    import umap
    reducer = umap.UMAP(
        n_neighbors=n_neighbors, min_dist=min_dist, n_components=2,
        metric="cosine", random_state=random_state, low_memory=True,
    )
    return reducer.fit_transform(embeddings)


# ─── HDBSCAN ─────────────────────────────────────────────────────────────────

def run_hdbscan(reduced, min_cluster_size=10, max_cluster_size=60):
    """
    Run HDBSCAN on UMAP-reduced embeddings.
    Returns (labels, probabilities, clusterer).
    """
    import hdbscan
    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size, max_cluster_size=max_cluster_size,
        metric="euclidean", cluster_selection_method="eom", prediction_data=True,
    )
    labels = clusterer.fit_predict(reduced)
    probabilities = clusterer.probabilities_
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise = np.sum(labels == -1)
    print(f"[HDBSCAN] Clusters: {n_clusters}, Noise: {n_noise}, "
          f"min_cluster_size={min_cluster_size}")
    return labels, probabilities, clusterer


# ─── AUTO-TUNING LOOP ────────────────────────────────────────────────────────

def auto_cluster(embeddings, target_min=15, target_max=30, random_state=42):
    """
    Automatically tune UMAP + HDBSCAN to achieve between target_min and target_max clusters.
    Results are cached by embeddings hash.

    Too many clusters strategy:
      Primary:  Re-run HDBSCAN with progressively higher min_cluster_size (up to 5 attempts).
      Fallback: Centroid merge (only pairs with cosine similarity > 0.6).

    Too few clusters strategy:
      Reduce min_cluster_size iteratively, then re-tune UMAP if still insufficient.
    """
    cached = _load_cluster_cache(embeddings)
    if cached is not None:
        return cached

    umap_params = dict(n_neighbors=15, min_dist=0.1, n_components=10)
    hdbscan_params = dict(min_cluster_size=10, max_cluster_size=60)

    reduced_nd = run_umap(embeddings, **umap_params, random_state=random_state)
    reduced_2d = run_umap_2d(embeddings, n_neighbors=umap_params["n_neighbors"],
                              min_dist=umap_params["min_dist"], random_state=random_state)
    labels, probs, _ = run_hdbscan(reduced_nd, **hdbscan_params)
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)

    # ── Too few clusters → reduce min_cluster_size
    attempts = 0
    while n_clusters < target_min and attempts < 5:
        hdbscan_params["min_cluster_size"] = max(5, hdbscan_params["min_cluster_size"] - 5)
        print(f"[AutoCluster] Too few ({n_clusters}). "
              f"Trying min_cluster_size={hdbscan_params['min_cluster_size']}")
        labels, probs, _ = run_hdbscan(reduced_nd, **hdbscan_params)
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        attempts += 1

    if n_clusters < target_min:
        print(f"[AutoCluster] Still too few. Retuning UMAP (n_neighbors=15, min_dist=0.0)")
        umap_params.update(n_neighbors=15, min_dist=0.0)
        reduced_nd = run_umap(embeddings, **umap_params, random_state=random_state)
        reduced_2d = run_umap_2d(embeddings, n_neighbors=15, min_dist=0.0,
                                  random_state=random_state)
        hdbscan_params["min_cluster_size"] = 10
        labels, probs, _ = run_hdbscan(reduced_nd, **hdbscan_params)
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)

    # ── Too many clusters → PRIMARY: re-run HDBSCAN with higher min_cluster_size
    if n_clusters > target_max:
        print(f"[AutoCluster] Too many clusters ({n_clusters}). "
              f"Re-running HDBSCAN with higher min_cluster_size...")
        rerun_mcs = hdbscan_params["min_cluster_size"]
        for _ in range(5):
            rerun_mcs += 5
            print(f"[AutoCluster] Trying min_cluster_size={rerun_mcs}")
            new_labels, new_probs, _ = run_hdbscan(
                reduced_nd, min_cluster_size=rerun_mcs,
                max_cluster_size=hdbscan_params["max_cluster_size"]
            )
            new_n = len(set(new_labels)) - (1 if -1 in new_labels else 0)
            if new_n <= target_max:
                labels, probs = new_labels, new_probs
                n_clusters = new_n
                print(f"[AutoCluster] Re-clustering succeeded: {n_clusters} clusters.")
                break

        # ── FALLBACK: centroid merge with cosine similarity threshold
        if n_clusters > target_max:
            print(f"[AutoCluster] Still {n_clusters} clusters. "
                  f"Falling back to centroid merge (threshold=0.6)...")
            labels = _merge_clusters_by_centroid(reduced_nd, labels, target_max,
                                                  sim_threshold=0.6)
            n_clusters = len(set(labels)) - (1 if -1 in labels else 0)

    print(f"[AutoCluster] Final cluster count: {n_clusters}")
    _save_cluster_cache(embeddings, reduced_nd, reduced_2d, labels, probs)
    return reduced_nd, reduced_2d, labels, probs


def _merge_clusters_by_centroid(reduced, labels, target_max, sim_threshold=0.6):
    """
    Iteratively merge the two most similar clusters (by centroid cosine similarity)
    until n_clusters <= target_max.

    Only merges pairs where cosine similarity exceeds sim_threshold (default 0.6).
    Stops early if no pair meets the threshold — preserving semantically distinct clusters.
    """
    from sklearn.metrics.pairwise import cosine_similarity as cos_sim

    labels = labels.copy()
    cluster_ids = sorted(set(labels) - {-1})

    while len(cluster_ids) > target_max:
        centroids = {c: reduced[labels == c].mean(axis=0) for c in cluster_ids}
        centroid_matrix = np.array([centroids[c] for c in cluster_ids])
        sim = cos_sim(centroid_matrix)
        np.fill_diagonal(sim, -1)

        max_sim = float(np.max(sim))
        if max_sim < sim_threshold:
            print(f"[CentroidMerge] Max similarity {max_sim:.3f} < {sim_threshold}. "
                  f"Stopping with {len(cluster_ids)} clusters.")
            break

        idx = np.unravel_index(np.argmax(sim), sim.shape)
        ci, cj = cluster_ids[idx[0]], cluster_ids[idx[1]]
        labels[labels == cj] = ci
        cluster_ids = sorted(set(labels) - {-1})

    return labels


# ─── TOP PAPERS PER CLUSTER ──────────────────────────────────────────────────

def get_top_papers(df, reduced, labels, probs):
    """
    For each cluster, select top papers by Euclidean distance to centroid.

    top_n = 5 if cluster size > 15, else 3.

    Returns dict: cluster_id → list of {doi, title, abstract, distance}
    """
    cluster_ids = sorted(set(labels) - {-1})
    top_papers = {}

    for cid in cluster_ids:
        mask = labels == cid
        idx = np.where(mask)[0]
        cluster_size = int(mask.sum())
        top_n = 5 if cluster_size > 15 else 3

        cluster_reduced = reduced[mask]
        centroid = cluster_reduced.mean(axis=0)
        distances = np.linalg.norm(cluster_reduced - centroid, axis=1)

        sorted_idx = idx[np.argsort(distances)]
        top_idx = sorted_idx[:top_n]

        top_papers[cid] = [
            {
                "doi": df.iloc[i]["DOI"],
                "title": df.iloc[i]["Title"],
                "abstract": df.iloc[i]["Abstract"],
                "distance": float(distances[np.where(idx == i)[0][0]]),
            }
            for i in top_idx
        ]

    return top_papers


# ─── METRICS ─────────────────────────────────────────────────────────────────

def compute_silhouette(reduced, labels):
    """Silhouette score on non-noise points."""
    mask = labels != -1
    if mask.sum() < 2 or len(set(labels[mask])) < 2:
        return 0.0
    try:
        return float(silhouette_score(reduced[mask], labels[mask], metric="euclidean"))
    except Exception:
        return 0.0


def compute_cluster_coherence(embeddings, labels):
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
