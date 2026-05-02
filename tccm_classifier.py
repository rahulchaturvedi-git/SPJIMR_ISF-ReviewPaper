"""
tccm_classifier.py — TCCM (Theory, Context, Characteristics, Methodology) classification
                      and KeyBERT keyword extraction for each cluster.

For each cluster the LLM is asked to return a structured JSON with four fields:
  - theory         : Theoretical foundations or frameworks referenced
  - context        : Research domain / application area / industry context
  - characteristics: Key attributes or properties of the research
  - methodology    : Research methods, techniques, or tools used

KeyBERT is used to extract top n-gram keywords from the cluster's combined_text_clean
(lowercased, normalised) for display alongside the TCCM classification.

LLM calls use temperature=0 for reproducibility.
"""

import json
import re
from pathlib import Path
from typing import Optional

CACHE_DIR = Path("cache/tccm")
CACHE_DIR.mkdir(parents=True, exist_ok=True)


# ─── KEYBERT KEYWORDS ─────────────────────────────────────────────────────────

def extract_keywords(
    texts: list[str],
    top_n: int = 8,
    ngram_range: tuple = (1, 2),
) -> list[str]:
    """
    Extract top keywords from a list of text strings using KeyBERT.

    Args:
        texts      : List of clean (lowercased) texts for the cluster.
        top_n      : Number of keywords to return.
        ngram_range: Tuple (min_n, max_n) for n-gram extraction.

    Returns:
        List of top keyword strings, e.g. ["machine learning", "neural network", ...]
    """
    try:
        from keybert import KeyBERT
        kw_model = KeyBERT()
        combined = " ".join(texts)
        keywords = kw_model.extract_keywords(
            combined,
            keyphrase_ngram_range=ngram_range,
            stop_words="english",
            top_n=top_n,
            use_mmr=True,       # Maximal Marginal Relevance for diversity
            diversity=0.5,
        )
        return [kw for kw, _score in keywords]
    except Exception as e:
        print(f"[KeyBERT] Warning: keyword extraction failed — {e}")
        return []


# ─── TCCM CACHE ───────────────────────────────────────────────────────────────

def _cache_path(cluster_id: int) -> Path:
    return CACHE_DIR / f"tccm_{cluster_id}.json"


def _load_tccm_cache(cluster_id: int) -> Optional[dict]:
    p = _cache_path(cluster_id)
    if p.exists():
        try:
            return json.loads(p.read_text())
        except Exception:
            return None
    return None


def _save_tccm_cache(cluster_id: int, result: dict) -> None:
    try:
        _cache_path(cluster_id).write_text(json.dumps(result, indent=2))
    except Exception as e:
        print(f"[TCCM] Warning: could not save cache for cluster {cluster_id}: {e}")


# ─── LLM PROMPT ──────────────────────────────────────────────────────────────

def _build_prompt(top_papers: list[dict]) -> str:
    text_block = "\n".join(
        f"Paper {i+1}: {p['title']}\nAbstract: {p['abstract'][:500]}"
        for i, p in enumerate(top_papers)
    )
    return f"""You are an expert research analyst specialising in systematic literature reviews.

The following papers belong to the same research cluster:
{text_block}

Task: Classify this research cluster using the TCCM framework.
Return ONLY a valid JSON object with exactly these four keys:

{{
  "theory": "Theoretical foundations, models, or frameworks referenced (e.g., Agency Theory, TAM, Resource-Based View)",
  "context": "Research domain, application area, or industry (e.g., Healthcare AI, Supply Chain, SMEs in emerging markets)",
  "characteristics": "Key attributes or properties of the research (e.g., longitudinal, cross-sectional, empirical, conceptual)",
  "methodology": "Research methods, techniques, or tools used (e.g., SEM, case study, meta-analysis, NLP, regression)"
}}

Rules:
- Each value must be a single concise phrase (max 15 words).
- Do NOT include explanations, markdown, or any text outside the JSON object.
- If a dimension is not clearly evidenced by the papers, write "Not specified".
"""


# ─── MAIN CLASSIFIER ──────────────────────────────────────────────────────────

def classify_tccm(cluster_id: int, top_papers: list[dict]) -> dict:
    """
    Classify a cluster using the TCCM framework via LLM.
    Results are cached to disk.

    Returns dict:
        {theory, context, characteristics, methodology}
    """
    cached = _load_tccm_cache(cluster_id)
    if cached:
        print(f"[TCCM] Cache hit for cluster {cluster_id}")
        return cached

    from labeling import call_llm

    system = (
        "You are a systematic literature review expert. "
        "Always respond with valid JSON only. No markdown, no explanation."
    )
    prompt = _build_prompt(top_papers)

    try:
        response = call_llm(prompt, system=system)
        # Extract JSON from the response (handle any surrounding whitespace/text)
        json_match = re.search(r"\{.*\}", response, re.DOTALL)
        if not json_match:
            raise ValueError(f"No JSON found in LLM response: {response[:200]}")

        result = json.loads(json_match.group())

        # Validate expected keys
        expected = {"theory", "context", "characteristics", "methodology"}
        missing = expected - set(result.keys())
        if missing:
            for k in missing:
                result[k] = "Not specified"

        _save_tccm_cache(cluster_id, result)
        print(f"[TCCM] Cluster {cluster_id}: theory='{result.get('theory', '')[:40]}'")
        return result

    except Exception as e:
        print(f"[TCCM] Error for cluster {cluster_id}: {e}")
        fallback = {
            "theory": "Not specified",
            "context": "Not specified",
            "characteristics": "Not specified",
            "methodology": "Not specified",
        }
        return fallback


# ─── BATCH RUNNER ─────────────────────────────────────────────────────────────

def run_tccm_for_all_clusters(
    top_papers: dict,
    df_clean_texts: dict,
) -> dict:
    """
    Run TCCM classification and keyword extraction for all clusters.

    Args:
        top_papers     : dict mapping cluster_id → list of paper dicts
        df_clean_texts : dict mapping cluster_id → list of combined_text_clean strings

    Returns:
        dict mapping cluster_id → {theory, context, characteristics, methodology, keywords}
    """
    results = {}
    for cid, papers in top_papers.items():
        tccm = classify_tccm(cid, papers)
        keywords = extract_keywords(df_clean_texts.get(cid, []))
        results[cid] = {**tccm, "keywords": keywords}
    return results
