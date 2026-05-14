"""
tccm_classifier.py — Robust TCCM Classification.

FIXES:
1. Uses clean_json_response to handle "Expecting delimiter" errors.
2. Improved prompt for stricter JSON formatting.
"""

import json
import re
from pathlib import Path
from typing import Optional
from labeling import call_llm, clean_json_response

CACHE_DIR = Path("cache/tccm")
CACHE_DIR.mkdir(parents=True, exist_ok=True)

_KW_MODEL = None

def _get_kw_model():
    global _KW_MODEL
    if _KW_MODEL is None:
        from keybert import KeyBERT
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer('all-MiniLM-L6-v2')
        _KW_MODEL = KeyBERT(model=model)
    return _KW_MODEL

def extract_keywords(texts: list[str], top_n: int = 8, ngram_range: tuple = (1, 2)) -> list[str]:
    try:
        kw_model = _get_kw_model()
        combined = " ".join(texts)
        keywords = kw_model.extract_keywords(
            combined,
            keyphrase_ngram_range=ngram_range,
            stop_words="english",
            top_n=top_n,
            use_mmr=True,
            diversity=0.5,
        )
        return [kw for kw, _score in keywords]
    except Exception: return []

def _cache_path(cluster_id: int) -> Path:
    return CACHE_DIR / f"tccm_{cluster_id}.json"

def _load_tccm_cache(cluster_id: int) -> Optional[dict]:
    p = _cache_path(cluster_id)
    if p.exists():
        try: return json.loads(p.read_text())
        except: return None
    return None

def classify_tccm(cluster_id: int, top_papers: list[dict]) -> dict:
    cached = _load_tccm_cache(cluster_id)
    if cached: return cached

    text_block = "\n".join([f"P{i+1}: {p['title']}" for i, p in enumerate(top_papers)])
    prompt = f"""Classify this cluster into TCCM framework. 
    Return ONLY JSON with these exact keys: "theory", "context", "characteristics", "methodology".
    
    Papers:
    {text_block}
    """
    
    try:
        raw_response = call_llm(prompt, system="You are a research bot that outputs ONLY valid JSON.")
        result = clean_json_response(raw_response)
        
        # Ensure all keys exist
        final = {}
        for k in ["theory", "context", "characteristics", "methodology"]:
            final[k] = result.get(k, "Not specified")
            
        _cache_path(cluster_id).write_text(json.dumps(final, indent=2))
        return final
    except Exception as e:
        print(f"[TCCM] Error {cluster_id}: {e}")
        return {k: "Not specified" for k in ["theory", "context", "characteristics", "methodology"]}

def run_tccm_for_all_clusters(top_papers: dict, df_clean_texts: dict) -> dict:
    results = {}
    for cid, papers in top_papers.items():
        tccm = classify_tccm(cid, papers)
        keywords = extract_keywords(df_clean_texts.get(cid, []))
        results[cid] = {**tccm, "keywords": keywords}
    return results
