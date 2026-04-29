"""
ai_council.py — Multi-agent AI Council for label validation and selection.

Three agents evaluate each candidate label using MULTIPLE LLMs:
  Agent 1: Semantic Similarity (Groq + HF + Ollama)
  Agent 2: Keyword Coverage (Groq + HF + Ollama)
  Agent 3: Clarity & Academic Quality (Groq + HF + Ollama)

Final label = weighted average score across all 3 agents + all LLM responses.
"""

import re
import json
import hashlib
from pathlib import Path
from typing import Optional
from labeling import call_llm, call_llm_parallel

CACHE_DIR = Path("cache/council")
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# Weights for agents
WEIGHTS = {"semantic": 0.40, "keyword": 0.30, "clarity": 0.30}

MULTI_TOPIC_RUBRIC = (
    "If the cluster contains papers from multiple subtopics, "
    "the label should explicitly cover ALL major subtopics (e.g., 'X & Y'). "
    "A vague umbrella term that hides diversity should be penalized."
)


# ─── SCORING HELPERS ─────────────────────────────────────────────────────────

def _parse_score(text: str) -> float:
    """Extract a 0–1 float from LLM output."""
    text = text.strip()
    # Try to find a decimal or fraction
    matches = re.findall(r"\b(0\.\d+|1\.0+|0|1)\b", text)
    if matches:
        return min(max(float(matches[0]), 0.0), 1.0)
    # Try percentage
    pct = re.findall(r"(\d+)\s*%", text)
    if pct:
        return min(max(float(pct[0]) / 100, 0.0), 1.0)
    # Try integer 0–10
    ints = re.findall(r"\b([0-9]|10)\b", text)
    if ints:
        return min(max(float(ints[0]) / 10, 0.0), 1.0)
    return 0.5  # fallback neutral


def _parse_score_and_reason(text: str) -> tuple[float, str]:
    score = _parse_score(text)
    # Try to extract reasoning
    lines = [l.strip() for l in text.strip().splitlines() if l.strip()]
    reason = " ".join(lines[:3]) if lines else text[:200]
    return score, reason


# ─── CACHE ───────────────────────────────────────────────────────────────────

def _council_cache_key(cluster_id: int, label: str, agent: str) -> str:
    content = f"{cluster_id}|{label}|{agent}"
    return hashlib.md5(content.encode()).hexdigest()


def _load_council_cache(key: str) -> Optional[dict]:
    p = CACHE_DIR / f"{key}.json"
    if p.exists():
        return json.loads(p.read_text())
    return None


def _save_council_cache(key: str, data: dict):
    p = CACHE_DIR / f"{key}.json"
    p.write_text(json.dumps(data))


# ─── MULTI-LLM AGGREGATION ───────────────────────────────────────────────────

def _call_llm_multi(prompt: str, system: str = "") -> tuple[float, str, dict]:
    """
    Call multiple LLMs in parallel and aggregate scores.
    Returns: (average_score, primary_response, {"groq": score, "huggingface": score, ...})
    """
    responses = call_llm_parallel(prompt, system)
    
    scores = {}
    primary_response = ""
    successful_models = []
    failed_models = []
    
    for model_name, response in responses.items():
        # Check if response is an error
        is_error = response.startswith("[") or "Error" in response or "FAILED" in response
        
        if is_error:
            failed_models.append(model_name)
            score = 0.5  # Use neutral score on error
        else:
            successful_models.append(model_name)
            score = _parse_score(response)
        
        scores[model_name] = score
        if not primary_response and not is_error:  # Use first successful response as primary
            primary_response = response
    
    # Print detailed status
    print("\n" + "─"*60)
    print(f"[AI Council] Model Results:")
    for model_name in successful_models:
        score = scores[model_name]
        print(f"  ✅ {model_name.upper():12} Score: {score:.3f}")
    for model_name in failed_models:
        print(f"  ❌ {model_name.upper():12} FAILED (using neutral 0.5)")
    print("─"*60 + "\n")
    
    # Average scores from all models
    avg_score = sum(scores.values()) / len(scores) if scores else 0.5
    
    return avg_score, primary_response, scores


# ─── AGENT 1: SEMANTIC SIMILARITY ────────────────────────────────────────────

def agent_semantic(cluster_id: int, label: str, top_papers: list[dict]) -> tuple[float, str]:
    """
    Score how semantically aligned the label is with the cluster's content (0–1).
    Uses multiple LLMs and returns average score.
    """
    key = _council_cache_key(cluster_id, label, "semantic")
    cached = _load_council_cache(key)
    if cached:
        print(f"[Agent Semantic] Using cached result for label '{label}'")
        return cached["score"], cached["reason"]

    text_block = "\n".join(
        f"- {p['title']}: {p['abstract'][:250]}" for p in top_papers
    )
    prompt = f"""You are a semantic relevance evaluator.

Cluster papers:
{text_block}

Proposed label: "{label}"

Task: Rate how semantically aligned this label is with the cluster's research content.
{MULTI_TOPIC_RUBRIC}

Instructions:
1. Think briefly about alignment.
2. Output a single score between 0.0 and 1.0 on the LAST line.
   Format: "Score: X.XX"
"""
    system = "You are an expert in semantic text similarity and scientific topic evaluation."
    
    print(f"\n[Agent Semantic] Evaluating label: '{label}'")
    try:
        score, reason, model_scores = _call_llm_multi(prompt, system=system)
        print(f"[Agent Semantic] Final Score: {score:.3f}")
    except Exception as e:
        score, reason = 0.5, f"LLM error: {e}"
        print(f"[Agent Semantic] ❌ Error: {e}")

    _save_council_cache(key, {"score": score, "reason": reason})
    return score, reason


# ─── AGENT 2: KEYWORD COVERAGE ────────────────────────────────────────────────

def agent_keyword_coverage(cluster_id: int, label: str, top_papers: list[dict]) -> tuple[float, str]:
    """
    Score how many key topics/keywords from the papers are covered by the label (0–1).
    Uses multiple LLMs and returns average score.
    """
    key = _council_cache_key(cluster_id, label, "keyword")
    cached = _load_council_cache(key)
    if cached:
        print(f"[Agent Keyword] Using cached result for label '{label}'")
        return cached["score"], cached["reason"]

    titles_block = "\n".join(f"- {p['title']}" for p in top_papers)
    prompt = f"""You are a keyword coverage evaluator.

Paper titles from this research cluster:
{titles_block}

Proposed label: "{label}"

Task: Evaluate what fraction of the major research keywords and topics 
from these titles are captured in the label.
{MULTI_TOPIC_RUBRIC}

Instructions:
1. List the 3–5 key topics from the titles.
2. Check which are represented in the label.
3. Output a coverage score between 0.0 and 1.0 on the LAST line.
   Format: "Score: X.XX"
"""
    system = "You are a scientific keyword and topic coverage evaluator."
    
    print(f"\n[Agent Keyword] Evaluating label: '{label}'")
    try:
        score, reason, model_scores = _call_llm_multi(prompt, system=system)
        print(f"[Agent Keyword] Final Score: {score:.3f}")
    except Exception as e:
        score, reason = 0.5, f"LLM error: {e}"
        print(f"[Agent Keyword] ❌ Error: {e}")

    _save_council_cache(key, {"score": score, "reason": reason})
    return score, reason


# ─── AGENT 3: CLARITY & ACADEMIC QUALITY ─────────────────────────────────────

def agent_clarity(cluster_id: int, label: str, top_papers: list[dict]) -> tuple[float, str]:
    """
    Score the label's conciseness, meaningfulness, and publication-readiness (0–1).
    Uses multiple LLMs and returns average score.
    """
    key = _council_cache_key(cluster_id, label, "clarity")
    cached = _load_council_cache(key)
    if cached:
        print(f"[Agent Clarity] Using cached result for label '{label}'")
        return cached["score"], cached["reason"]

    prompt = f"""You are an academic writing quality evaluator.

Proposed cluster label: "{label}"

Evaluate this label on:
1. Conciseness (is it appropriately brief?)
2. Clarity (is it unambiguous and precise?)
3. Academic quality (suitable for a research publication or systematic review?)
4. Informativeness (does it tell a researcher what the cluster is about?)

{MULTI_TOPIC_RUBRIC}

Output a quality score between 0.0 and 1.0 on the LAST line.
Format: "Score: X.XX"
"""
    system = "You are an expert academic editor and scientific communication specialist."
    
    print(f"\n[Agent Clarity] Evaluating label: '{label}'")
    try:
        score, reason, model_scores = _call_llm_multi(prompt, system=system)
        print(f"[Agent Clarity] Final Score: {score:.3f}")
    except Exception as e:
        score, reason = 0.5, f"LLM error: {e}"
        print(f"[Agent Clarity] ❌ Error: {e}")

    _save_council_cache(key, {"score": score, "reason": reason})
    return score, reason


# ─── COUNCIL DECISION ────────────────────────────────────────────────────────

def evaluate_label(cluster_id: int, label: str, top_papers: list[dict]) -> dict:
    """
    Run all 3 agents on a single label candidate.
    Returns dict with individual scores and weighted final score.
    """
    sem_score, sem_reason = agent_semantic(cluster_id, label, top_papers)
    kw_score, kw_reason = agent_keyword_coverage(cluster_id, label, top_papers)
    cl_score, cl_reason = agent_clarity(cluster_id, label, top_papers)

    final_score = (
        WEIGHTS["semantic"] * sem_score
        + WEIGHTS["keyword"] * kw_score
        + WEIGHTS["clarity"] * cl_score
    )

    return {
        "label": label,
        "scores": {
            "semantic": round(sem_score, 3),
            "keyword": round(kw_score, 3),
            "clarity": round(cl_score, 3),
            "final": round(final_score, 3),
        },
        "reasons": {
            "semantic": sem_reason,
            "keyword": kw_reason,
            "clarity": cl_reason,
        },
    }


def run_council(cluster_id: int, candidates: dict, top_papers: list[dict]) -> dict:
    """
    Run AI Council on all 3 label candidates using all available LLMs.
    Returns:
        {
            'final_label': str,
            'candidates': {approach: {label, scores, reasons}},
            'justification': str
        }
    """
    from labeling import _check_available_models
    
    # Show which LLMs are being used
    available = _check_available_models()
    active_models = [m.upper() for m, is_av in available.items() if is_av]
    
    print("\n" + "="*70)
    print(f"[AI Council] STARTING EVALUATION FOR CLUSTER {cluster_id}")
    print(f"[AI Council] Active LLMs: {', '.join(active_models) if active_models else 'NONE'}")
    print("="*70)
    
    print(f"\n[AI Council] Evaluating {len(candidates)} label candidates...")
    evaluated = {}
    for approach, label in candidates.items():
        evaluated[approach] = evaluate_label(cluster_id, label, top_papers)

    # Select winner
    best_approach = max(evaluated, key=lambda k: evaluated[k]["scores"]["final"])
    best = evaluated[best_approach]

    justification = (
        f"Selected '{best['label']}' ({best_approach} approach) "
        f"with final score {best['scores']['final']:.3f} "
        f"(semantic={best['scores']['semantic']:.2f}, "
        f"keyword={best['scores']['keyword']:.2f}, "
        f"clarity={best['scores']['clarity']:.2f})"
    )
    
    # Print final summary
    print("\n" + "="*70)
    print(f"[AI Council] EVALUATION COMPLETE")
    print(f"[AI Council] Winner: '{best['label']}' (Score: {best['scores']['final']:.3f})")
    print(f"[AI Council] Active Models Used: {', '.join(active_models) if active_models else 'NONE'}")
    print("="*70 + "\n")

    return {
        "final_label": best["label"],
        "winning_approach": best_approach,
        "candidates": evaluated,
        "justification": justification,
        "active_models": active_models,
    }


def compute_label_confidence(council_result: dict) -> float:
    """
    Label Confidence Score = average of the 3 agents' scores for the winning label.
    """
    scores = council_result["candidates"][council_result["winning_approach"]]["scores"]
    return round((scores["semantic"] + scores["keyword"] + scores["clarity"]) / 3, 3)
