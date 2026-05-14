"""
clustering.py — Optimized for Tightly Packed Islands.

MAX OPTIMIZATION:
1. Tight Islands: Lower n_neighbors (20) and min_dist (0.01) to force distinct separation.
2. Dense Cores: Set min_samples = min_cluster_size to ensure high-density clusters.
3. Selective Absorption: Only pulls noise into a cluster if it's exceptionally close.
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

TARGET_CLUSTERS = 15

def _hash_array(arr: np.ndarray) -> str:
    return hashlib.md5(arr.tobytes()).hexdigest()

# ─── UMAP ───────────────────────────────────────────────────────────────────

def run_umap_optimized(embeddings: np.ndarray, n_components: int = 10):
    emb_hash = _hash_array(embeddings)
    cache_file = CACHE_DIR / f"umap_{emb_hash}_{n_components}d_v3.pkl"
    
    if cache_file.exists():
        return pickle.load(open(cache_file, "rb"))

    import umap
    import warnings
    warnings.filterwarnings("ignore", message=".*n_jobs value 1 overridden.*")
    
    print(f"[UMAP] Reducing to {n_components}D (min_dist=0.01 for tightness)...")
    reducer = umap.UMAP(
        n_neighbors=20,      # Focused on local clusters
        min_dist=0.01,       # Forces tighter packing
        n_components=n_components,
        metric="cosine",
        random_state=42,
        n_jobs=1
    )
    reduced = reducer.fit_transform(embeddings)
    pickle.dump(reduced, open(cache_file, "wb"))
    return reduced

def run_umap_2d_optimized(embeddings: np.ndarray):
    emb_hash = _hash_array(embeddings)
    cache_file = CACHE_DIR / f"umap_{emb_hash}_2d_v3.pkl"
    if cache_file.exists():
        return pickle.load(open(cache_file, "rb"))

    import umap
    reducer = umap.UMAP(
        n_neighbors=20, 
        min_dist=0.05,        # Small distance for visual separation
        n_components=2, 
        metric="cosine", 
        random_state=42, 
        n_jobs=1
    )
    reduced = reducer.fit_transform(embeddings)
    pickle.dump(reduced, open(cache_file, "wb"))
    return reduced

# ─── HDBSCAN ────────────────────────────────────────────────────────────────

def run_hdbscan_strict(reduced, min_cluster_size=10, absorption_target=150):
    from sklearn.cluster import HDBSCAN
    
    # Setting min_samples = min_cluster_size is the key to TIGHT clusters
    clusterer = HDBSCAN(
        min_cluster_size=min_cluster_size, 
        min_samples=min_cluster_size, # Tightest core requirement
        cluster_selection_method="leaf"
    )
    labels = clusterer.fit_predict(reduced)
    
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise = int(np.sum(labels == -1))
    
    # SELECTIVE ABSORPTION: Only absorb if noise is extremely close to a cluster centroid
    if n_noise > absorption_target and n_clusters > 0:
        from sklearn.metrics import pairwise_distances_argmin_min
        noise_mask = (labels == -1)
        cluster_mask = (labels != -1)
        
        noise_points = reduced[noise_mask]
        cluster_points = reduced[cluster_mask]
        cluster_labels = labels[cluster_mask]
        
        nearest_indices, distances = pairwise_distances_argmin_min(noise_points, cluster_points)
        
        # Only absorb points in the bottom 50% of distances to keep clusters tight
        # This prevents "bloating" clusters into each other
        dist_threshold = np.median(distances)
        absorb_mask = distances <= dist_threshold
        
        new_labels = labels.copy()
        temp_noise_labels = new_labels[noise_mask]
        temp_noise_labels[absorb_mask] = cluster_labels[nearest_indices[absorb_mask]]
        new_labels[noise_mask] = temp_noise_labels
        
        labels = new_labels
        n_noise = int(np.sum(labels == -1))
        n_clusters = len(set(labels))
            
    return labels, clusterer.probabilities_, n_clusters, n_noise

# ─── AUTO-TUNING LOOP ────────────────────────────────────────────────────────

def auto_cluster(embeddings, target_clusters=TARGET_CLUSTERS):
    emb_hash = _hash_array(embeddings)
    full_cache = CACHE_DIR / f"tight_full_{emb_hash}_{target_clusters}.pkl"
    
    if full_cache.exists():
        full_cache.unlink()

    reduced_nd = run_umap_optimized(embeddings, n_components=10)
    reduced_2d = run_umap_2d_optimized(embeddings)

    n = len(reduced_nd)
    lo, hi = 5, n // 10
    best_labels, best_probs, best_n, best_dist = None, None, 0, 999

    print(f"[AutoCluster] Iterative tuning for exactly {target_clusters} tight clusters...")
    
    for _ in range(15):
        mid = (lo + hi) // 2
        labels, probs, n_clusters, n_noise = run_hdbscan_strict(reduced_nd, min_cluster_size=mid)
        
        dist = abs(n_clusters - target_clusters)
        if dist < best_dist:
            best_dist, best_labels, best_probs, best_n = dist, labels.copy(), probs.copy(), n_clusters
        
        if n_clusters == target_clusters:
            break
        elif n_clusters > target_clusters:
            lo = mid + 1
        else:
            hi = mid - 1
        if lo > hi: break

    results = (reduced_nd, reduced_2d, best_labels, best_probs)
    pickle.dump(results, open(full_cache, "wb"))
    print(f"[AutoCluster] Result: {best_n} clusters, noise={np.sum(best_labels==-1)}")
    return results

def get_top_papers(df, reduced, labels, probs):
    cluster_ids = sorted(set(labels) - {-1})
    top_papers = {}
    for cid in cluster_ids:
        mask = (labels == cid)
        idx = np.where(mask)[0]
        c_probs = probs[mask]
        top_local_idx = np.argsort(c_probs)[::-1][:5]
        top_global_idx = idx[top_local_idx]
        top_papers[cid] = [
            {"doi": df.iloc[i]["DOI"], "title": df.iloc[i]["Title"], "abstract": df.iloc[i]["Abstract"]} 
            for i in top_global_idx
        ]
    return top_papers

def compute_silhouette(reduced, labels):
    mask = labels != -1
    if mask.sum() < 2 or len(set(labels[mask])) < 2: return 0.0
    return float(silhouette_score(reduced[mask], labels[mask]))

def compute_cluster_coherence(embeddings, labels):
    cluster_ids = sorted(set(labels) - {-1})
    coherence = {}
    for cid in cluster_ids:
        mask = labels == cid
        cluster_emb = embeddings[mask]
        centroid = cluster_emb.mean(axis=0, keepdims=True)
        sims = cosine_similarity(cluster_emb, centroid).flatten()
        coherence[cid] = float(sims.mean())
    return coherence
