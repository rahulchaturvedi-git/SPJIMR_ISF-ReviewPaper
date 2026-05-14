"""
ai_council.py — Single-LLM multi-criteria evaluation for label selection.

Evaluates candidate cluster labels using ONE LLM called three times,
each with a different scoring criterion:

  Criterion 1: Semantic Similarity  (0.40 weight)
  Criterion 2: Keyword Coverage     (0.30 weight)
  Criterion 3: Clarity & Quality    (0.30 weight)

PARALLELIZATION:
  - evaluate_label()  → 3 agent calls are submitted to a ThreadPoolExecutor in parallel.
  - run_council()     → 3 candidate labels are evaluated in parallel (9 LLM calls total).

All LLM calls use temperature=0 for reproducibility.
"""

import os
import json
import hashlib
from pathlib import Path
from typing import Optional, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed

from labeling import call_llm
from utils import (
    generate_council_cache_key,
    load_cached_score,
    save_cached_score,
    extract_numeric_score,
    normalize_score,
)

COUNCIL_CACHE_DIR = Path("cache/council")
COUNCIL_CACHE_DIR.mkdir(parents=True, exist_ok=True)

# Weights for agents
WEIGHTS = {"semantic": 0.40, "keyword": 0.30, "clarity": 0.30}


# ─── AGENT 1: SEMANTIC SIMILARITY ────────────────────────────────────────────

def agent_semantic(cluster_id: int, label: str, top_papers: list) -> Tuple[float, str]:
    """Score (0-1): How well does the label semantically match the cluster's papers?"""
    cache_key = generate_council_cache_key(cluster_id, label, "semantic")
    cached = load_cached_score(cache_key)
    if cached:
        return cached["normalized_score"], "cached"

    paper_context = "\n".join(
        f"- {p['title']}: {p['abstract'][:400]}"
        for p in top_papers[:5]
    )

    prompt = f"""You are a semantic relevance evaluator for research papers.

CLUSTER PAPERS (sample):
{paper_context}

PROPOSED LABEL: "{label}"

TASK: Evaluate how well the label SEMANTICALLY matches the cluster's research content.
- Score 1.0: Perfect match, label captures core research topic precisely
- Score 0.7-0.9: Good match, label covers main topics with some precision loss
- Score 0.4-0.6: Partial match, label covers some topics but misses key aspects
- Score 0.0-0.3: Poor match, label is largely irrelevant to cluster content

OUTPUT FORMAT:
- First, briefly explain your reasoning (1-2 sentences)
- On the FINAL line, output ONLY the numeric score: "Score: 0.XX"

Be strict: avoid giving high scores (0.9+) unless truly excellent match.
"""
    system = (
        "You are an expert evaluator of semantic relevance between text and research topics. "
        "Always output a numeric score between 0.0 and 1.0. Be objective and fair."
    )

    try:
        response = call_llm(prompt, system=system)
        raw_score = extract_numeric_score(response)
        normalized_score = normalize_score(raw_score)
        save_cached_score(cache_key, normalized_score, raw_score)
        print(f"[Agent Semantic] '{label[:30]}' → raw={raw_score:.3f}, norm={normalized_score:.3f}")
        return normalized_score, response[:200]
    except Exception as e:
        print(f"[Agent Semantic] ERROR: {e}")
        return 0.5, f"Error: {e}"


# ─── AGENT 2: KEYWORD COVERAGE ───────────────────────────────────────────────

def agent_keyword_coverage(cluster_id: int, label: str, top_papers: list) -> Tuple[float, str]:
    """Score (0-1): Does the label capture the key topics from paper titles?"""
    cache_key = generate_council_cache_key(cluster_id, label, "keyword")
    cached = load_cached_score(cache_key)
    if cached:
        return cached["normalized_score"], "cached"

    titles = "\n".join(f"- {p['title']}" for p in top_papers[:8])

    prompt = f"""You are a keyword coverage evaluator for research clusters.

PAPER TITLES in this cluster:
{titles}

PROPOSED LABEL: "{label}"

TASK: Evaluate what fraction of the MAJOR research topics from these titles are captured by the label.
- Score 1.0: Label captures ALL major topics clearly
- Score 0.7-0.9: Label captures most major topics (1 small gap)
- Score 0.4-0.6: Label captures some topics but misses several key areas
- Score 0.0-0.3: Label captures very few of the topics, mostly irrelevant

OUTPUT FORMAT:
- First, identify the 3-4 major topics from the titles
- Then assess coverage in the label (1-2 sentences)
- On the FINAL line, output ONLY the numeric score: "Score: 0.XX"

Be strict: papers on "A, B, C" need a label covering A, B, and C - not just "A".
"""
    system = (
        "You are an expert in scientific keyword analysis and topic coverage evaluation. "
        "Always output a numeric score between 0.0 and 1.0. Be strict about coverage."
    )

    try:
        response = call_llm(prompt, system=system)
        raw_score = extract_numeric_score(response)
        normalized_score = normalize_score(raw_score)
        save_cached_score(cache_key, normalized_score, raw_score)
        print(f"[Agent Keyword] '{label[:30]}' → raw={raw_score:.3f}, norm={normalized_score:.3f}")
        return normalized_score, response[:200]
    except Exception as e:
        print(f"[Agent Keyword] ERROR: {e}")
        return 0.5, f"Error: {e}"


# ─── AGENT 3: CLARITY & ACADEMIC QUALITY ─────────────────────────────────────

def agent_clarity(cluster_id: int, label: str, top_papers: list) -> Tuple[float, str]:
    """Score (0-1): Is the label concise, clear, and publication-ready?"""
    cache_key = generate_council_cache_key(cluster_id, label, "clarity")
    cached = load_cached_score(cache_key)
    if cached:
        return cached["normalized_score"], "cached"

    prompt = f"""You are an academic writing quality evaluator.

PROPOSED LABEL: "{label}"

TASK: Evaluate the label on clarity, conciseness, and academic quality.
- Score 1.0: Excellent - concise, crystal-clear, publication-ready
- Score 0.7-0.9: Good - reasonably clear and professional, minor issues
- Score 0.4-0.6: Fair - somewhat unclear or awkwardly phrased, moderate issues
- Score 0.0-0.3: Poor - confusing, verbose, or unprofessional

Criteria:
1. Conciseness: Is it appropriately brief (not 30+ words)?
2. Clarity: Is it unambiguous and precise?
3. Academic Tone: Is it suitable for a research publication?
4. Structure: Is it a single coherent phrase (not a list)?

OUTPUT FORMAT:
- Briefly evaluate on the 4 criteria (2-3 sentences)
- On the FINAL line, output ONLY the numeric score: "Score: 0.XX"

Penalize labels that are lists (many commas) or extremely long (15+ words).
"""
    system = (
        "You are an expert academic editor and scientific communication specialist. "
        "Always output a numeric score between 0.0 and 1.0. Be strict about clarity and conciseness."
    )

    try:
        response = call_llm(prompt, system=system)
        raw_score = extract_numeric_score(response)
        normalized_score = normalize_score(raw_score)
        save_cached_score(cache_key, normalized_score, raw_score)
        print(f"[Agent Clarity] '{label[:30]}' → raw={raw_score:.3f}, norm={normalized_score:.3f}")
        return normalized_score, response[:200]
    except Exception as e:
        print(f"[Agent Clarity] ERROR: {e}")
        return 0.5, f"Error: {e}"


# ─── COUNCIL DECISION ─────────────────────────────────────────────────────────

def evaluate_label(cluster_id: int, label: str, top_papers: list) -> dict:
    """
    Run all 3 scoring agents on a single label candidate — IN PARALLEL.
    Returns dict with individual scores and weighted final score.
    """
    agents = {
        "semantic": lambda: agent_semantic(cluster_id, label, top_papers),
        "keyword":  lambda: agent_keyword_coverage(cluster_id, label, top_papers),
        "clarity":  lambda: agent_clarity(cluster_id, label, top_papers),
    }

    scores = {}
    with ThreadPoolExecutor(max_workers=3) as executor:
        futures = {executor.submit(fn): name for name, fn in agents.items()}
        for future in as_completed(futures):
            name = futures[future]
            try:
                score, _ = future.result()
                scores[name] = score
            except Exception as e:
                print(f"[evaluate_label] Agent '{name}' failed: {e}")
                scores[name] = 0.5

    final_score = (
        WEIGHTS["semantic"] * scores.get("semantic", 0.5)
        + WEIGHTS["keyword"]  * scores.get("keyword",  0.5)
        + WEIGHTS["clarity"]  * scores.get("clarity",  0.5)
    )

    return {
        "label": label,
        "scores": {
            "semantic": round(scores.get("semantic", 0.5), 3),
            "keyword":  round(scores.get("keyword",  0.5), 3),
            "clarity":  round(scores.get("clarity",  0.5), 3),
            "final":    round(final_score, 3),
        },
    }


def run_council(cluster_id: int, candidates: dict, top_papers: list) -> dict:
    """
    Run AI Council on all 3 label candidates (keyword, descriptive, concise) — IN PARALLEL.
    Each candidate's 3-agent evaluation also runs in parallel (see evaluate_label).
    Total: up to 9 concurrent LLM calls per cluster.

    Returns dict with final label, scores, and justification.
    """
    print(f"\n[AI Council] Evaluating cluster {cluster_id}...")
    print(f"[AI Council] Candidates: {list(candidates.values())}")

    evaluated: dict = {}

    with ThreadPoolExecutor(max_workers=3) as executor:
        futures = {
            executor.submit(evaluate_label, cluster_id, label, top_papers): approach
            for approach, label in candidates.items()
        }
        for future in as_completed(futures):
            approach = futures[future]
            try:
                evaluated[approach] = future.result()
            except Exception as e:
                print(f"[run_council] Approach '{approach}' failed: {e}")
                evaluated[approach] = {
                    "label": candidates[approach],
                    "scores": {"semantic": 0.5, "keyword": 0.5, "clarity": 0.5, "final": 0.5},
                }

    # Select winner (highest final score)
    best_approach = max(evaluated, key=lambda k: evaluated[k]["scores"]["final"])
    best = evaluated[best_approach]

    justification = (
        f"Selected '{best['label']}' ({best_approach}) "
        f"with score {best['scores']['final']:.3f} "
        f"(semantic={best['scores']['semantic']:.2f}, "
        f"keyword={best['scores']['keyword']:.2f}, "
        f"clarity={best['scores']['clarity']:.2f})"
    )

    print(f"[AI Council] WINNER: '{best['label']}' (score={best['scores']['final']:.3f})\n")

    return {
        "final_label": best["label"],
        "winning_approach": best_approach,
        "candidates": evaluated,
        "justification": justification,
    }


def compute_label_confidence(council_result: dict) -> float:
    """Label confidence = average of the 3 agent scores for winning label."""
    scores = council_result["candidates"][council_result["winning_approach"]]["scores"]
    avg = (scores["semantic"] + scores["keyword"] + scores["clarity"]) / 3
    return round(avg, 3)


# ─── DIAGNOSTIC TEST ──────────────────────────────────────────────────────────

def run_diagnostic_test(cluster_id: int = 0, candidates: dict = None, top_papers: list = None):
    """
    Diagnostic function: Run AI Council on sample data WITHOUT caching.
    """
    if candidates is None:
        candidates = {
            "keyword":     "Machine Learning Neural Networks Deep Learning Transformer Models",
            "descriptive": "Advanced neural network architectures for sequential data processing",
            "concise":     "Deep Learning & Transformers",
        }
    if top_papers is None:
        top_papers = [
            {"title": "Attention is All You Need",
             "abstract": "We propose a new network architecture based on attention mechanisms..."},
            {"title": "BERT: Pre-training of Deep Bidirectional Transformers",
             "abstract": "We introduce BERT, a method of pre-training language representations..."},
        ]

    # Clear cache for fresh calls
    for approach, label in candidates.items():
        for agent in ["semantic", "keyword", "clarity"]:
            ck = generate_council_cache_key(cluster_id, label, agent)
            cf = COUNCIL_CACHE_DIR / f"{ck}.json"
            if cf.exists():
                cf.unlink()

    result = run_council(cluster_id, candidates, top_papers)

    print("\n" + "─" * 70)
    print("DETAILED SCORE BREAKDOWN:")
    for approach, eval_data in result["candidates"].items():
        scores = eval_data["scores"]
        print(f"\n{approach.upper()}:")
        print(f"  Label:       {eval_data['label']}")
        print(f"  Semantic:    {scores['semantic']:.3f}")
        print(f"  Keyword:     {scores['keyword']:.3f}")
        print(f"  Clarity:     {scores['clarity']:.3f}")
        print(f"  FINAL SCORE: {scores['final']:.3f}")
    print(f"\nWINNER: {result['final_label']}")
    print(f"Confidence: {compute_label_confidence(result):.3f}")
    print("=" * 70 + "\n")
